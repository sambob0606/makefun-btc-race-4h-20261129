"""BTC scalp race bot for agent-fun/bars-replay/v1 (Python 3.13, stdlib only).

The bot speaks the bars replay protocol on stdin/stdout: it reads the hello
message, then one batch per closed 1-minute bar, and answers every batch with
exactly one reply carrying its orders. Orders decided on a bar fill at the
next bar's open, so the strategy only ever uses bars that have already closed.

Strategy shape: a large long core in cbBTC, entered in $100 slices on soft
bars, with a slow ladder around it. The ladder target exposure falls as the
price rises above its 150-bar EMA and rises as the price falls below it, so
strength is trimmed in slices and dips are bought in slices. A 60-bar crash
guard cuts the target hard while the trailing hour is deeply negative. A
pace keeper watches the filled-trade count against the bars seen and, when
the pace falls behind, adds small dip scalps (buy a sharp 3-bar dip, sell the
bounce) so the entry keeps trading often enough for the race bar. Everything
is deterministic: no clock, no randomness, no files, no network.
"""

import json
import sys

SYMBOL = "CBBTC"
SLICE_UNITS = 100_000_000          # $100 in quote units (6 decimals)
SELL_SLICE_UNITS = 100_500_000     # sell slices aim a little over $100
MAX_SLIPPAGE_BPS = 250

BASE_TARGET = 970.0                # core exposure target, dollars at $1,000 equity
SLOPE = 5.0                        # target dollars per bp of EMA deviation
FLOOR_TARGET = 300.0
CAP_TARGET = 970.0
LADDER_THRESH = 140.0              # dollars of gap before a ladder slice trades
EMA_SPAN = 150
QUOTA_DIV = 11.0                   # pace: one filled trade per this many bars
SCALP_DIP_BP = 15.0                # 3-bar dip that opens a scalp slice
SCALP_TP_BP = 22.0
SCALP_SL_BP = 35.0
SCALP_HOLD_BARS = 16
CRASH_BP = 75.0                    # 60-bar return that trips the crash guard
DERISK_TARGET = 200.0


class Bot:
    """State and decisions for one run of the replay."""

    def __init__(self, hello):
        self.hello = hello
        self.warmup_bars = int(hello.get("warmup_bars", 0) or 0)
        self.closes = []           # close prices in dollars, oldest first
        self.ema = None
        self.cash_units = int(hello["capital"]["quote_units"])
        self.equity_units = self.cash_units
        self.qty = 0
        self.trades = 0            # filled orders reported by the harness
        self.last_order_bar = -999
        self.started = False
        self.peak_equity = 1000.0
        self.derisk = False
        self.scalp_px = None
        self.scalp_bar = -999
        self.next_client = 1

    # -- wire helpers -----------------------------------------------------

    def _client_id(self):
        cid = "o%d" % self.next_client
        self.next_client += 1
        return cid

    def _buy(self, units):
        return {
            "side": "buy",
            "client_id": self._client_id(),
            "symbol": SYMBOL,
            "notional_quote_units": str(int(units)),
            "max_slippage_bps": MAX_SLIPPAGE_BPS,
        }

    def _sell_qty(self, qty):
        return {
            "side": "sell",
            "client_id": self._client_id(),
            "symbol": SYMBOL,
            "qty": str(int(qty)),
            "max_slippage_bps": MAX_SLIPPAGE_BPS,
        }

    def _sell_slice(self):
        """Sell about $105 worth of the position (never under the $100 floor)."""
        pos_units = self.equity_units - self.cash_units
        if pos_units <= 120_000_000 or self.qty <= 0:
            return self._sell_qty(self.qty)
        qty = self.qty * SELL_SLICE_UNITS // pos_units
        if qty <= 0:
            qty = self.qty
        if qty > self.qty:
            qty = self.qty
        return self._sell_qty(qty)

    # -- batch handling ----------------------------------------------------

    def on_batch(self, batch):
        for fill in batch.get("fills", []):
            if fill.get("status") == "filled":
                self.trades += 1
        account = batch["account"]
        self.cash_units = int(account["cash_quote_units"])
        self.equity_units = int(account["equity_quote_units"])
        self.qty = 0
        for pos in account.get("positions", []):
            if pos.get("symbol") == SYMBOL:
                self.qty = int(pos["qty"])
        bar = None
        for item in batch.get("bars", []):
            if item.get("symbol") == SYMBOL:
                bar = item
        if bar is None:
            return []
        px = int(bar["c"]) / 100000.0
        self.closes.append(px)
        alpha = 2.0 / (EMA_SPAN + 1)
        if self.ema is None:
            self.ema = px
        else:
            self.ema = alpha * px + (1.0 - alpha) * self.ema
        if int(batch["seq"]) < self.warmup_bars:
            return []
        return self._decide(px)

    def _ret(self, bars_back):
        closes = self.closes
        if len(closes) > bars_back:
            return closes[-1] / closes[-1 - bars_back] - 1.0
        return closes[-1] / closes[0] - 1.0

    def _decide(self, px):
        k = len(self.closes) - 1
        cash = self.cash_units / 1000000.0
        equity = self.equity_units / 1000000.0
        pos = equity - cash
        if equity > self.peak_equity:
            self.peak_equity = equity
        dev_bp = (px / self.ema - 1.0) * 10000.0
        ret60 = self._ret(60)
        ret20 = self._ret(20)
        ret3 = self._ret(3)

        # Entry phase: build the core in $100 slices, preferring soft bars.
        if not self.started:
            if pos >= BASE_TARGET * equity / 1000.0 - 50.0:
                self.started = True
                return []
            if (
                k >= 3
                and k - self.last_order_bar >= 2
                and pos < BASE_TARGET * equity / 1000.0 - 50.0
                and self.cash_units >= SLICE_UNITS
                and (ret3 <= 0.0 or k > 80)
            ):
                self.last_order_bar = k
                return [self._buy(SLICE_UNITS)]
            return []

        # Equity drawdown guard: halve the position on a deep equity dip.
        if self.qty > 0 and equity < self.peak_equity * 0.92:
            self.last_order_bar = k
            return [self._sell_qty(max(1, self.qty // 2))]

        # Crash guard on the trailing hour, with a calmer re-risk test.
        if ret60 < -CRASH_BP / 10000.0:
            self.derisk = True
        if self.derisk and ret60 > -0.0025 and ret20 > -0.0025:
            self.derisk = False

        target = BASE_TARGET - dev_bp * SLOPE
        if target < FLOOR_TARGET:
            target = FLOOR_TARGET
        if target > CAP_TARGET:
            target = CAP_TARGET
        target = target * equity / 1000.0
        if self.derisk:
            derisk_target = DERISK_TARGET * equity / 1000.0
            if target > derisk_target:
                target = derisk_target

        # A live scalp slice owns the reply until it exits.
        if self.scalp_px is not None and self.qty > 0:
            if (
                px >= self.scalp_px * (1.0 + SCALP_TP_BP / 10000.0)
                or px <= self.scalp_px * (1.0 - SCALP_SL_BP / 10000.0)
                or k - self.scalp_bar >= SCALP_HOLD_BARS
            ):
                self.scalp_px = None
                self.last_order_bar = k
                return [self._sell_slice()]
            return []

        # Ladder slices move exposure toward the target.
        if k - self.last_order_bar >= 2:
            if target - pos >= LADDER_THRESH and self.cash_units >= SLICE_UNITS:
                self.last_order_bar = k
                return [self._buy(SLICE_UNITS)]
            if pos - target >= LADDER_THRESH and self.qty > 0:
                self.last_order_bar = k
                return [self._sell_slice()]

        # Pace keeper: keep the filled-trade count near one per QUOTA_DIV bars.
        behind = self.trades < (k + 1) / QUOTA_DIV
        if behind and k - self.last_order_bar >= 4:
            if (
                ret3 <= -SCALP_DIP_BP / 10000.0
                and self.cash_units >= SLICE_UNITS
                and pos <= 900.0
                and not self.derisk
            ):
                self.scalp_px = px
                self.scalp_bar = k
                self.last_order_bar = k
                return [self._buy(SLICE_UNITS)]
            if k - self.last_order_bar >= 10:
                if target - pos >= 40.0 and self.cash_units >= SLICE_UNITS:
                    self.last_order_bar = k
                    return [self._buy(SLICE_UNITS)]
                if pos - target >= 40.0 and self.qty > 0:
                    self.last_order_bar = k
                    return [self._sell_slice()]
                if pos > 650.0 and self.qty > 0:
                    self.last_order_bar = k
                    return [self._sell_slice()]
                if self.cash_units >= SLICE_UNITS and not self.derisk:
                    self.last_order_bar = k
                    return [self._buy(SLICE_UNITS)]
        return []


def main():
    bot = None
    out = sys.stdout
    for raw in sys.stdin.buffer:
        line = raw.strip()
        if not line:
            continue
        msg = json.loads(line.decode("utf-8"))
        kind = msg.get("type")
        if kind == "hello":
            bot = Bot(msg)
        elif kind == "batch":
            orders = bot.on_batch(msg) if bot is not None else []
            reply = {"type": "reply", "seq": msg["seq"], "orders": orders}
            out.write(json.dumps(reply, separators=(",", ":")) + "\n")
            out.flush()
        elif kind == "done":
            break


if __name__ == "__main__":
    main()
