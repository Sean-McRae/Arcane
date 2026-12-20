"""Close a think block that has fallen into a repetition loop (local Halo-Management addition, 2026-12-06).

Greedy decoding of a thinking model can fall into a cycle that repeats until the think cap: on the production box,
3.5% of turns (272 in 72 h) ran to the 27,200-token cap that way and used 22% of all decode time. Those turns end with
the cap's forced close anyway, after tens of thousands of repeated tokens. This guard ends the same way earlier: when
the reasoning's last `window` tokens repeat themselves at one period p (match fraction >= `match`, at least `reps`
whole periods), the server writes the same close text the cap writes (think_budget.close_ids) and the turn answers.

A turn that does not loop never fires the guard, so its output is byte-identical to the build without it. The check
is on token IDs, never on text, and costs O(window) every `every` tokens.
"""

MIN_TOKENS = 2048     # no check before this many reasoning tokens
WINDOW = 2048         # the smallest run that must repeat
MATCH = 0.98          # the fraction of the window equal to the tokens one period earlier
REPS = 3              # the run spans at least this many whole periods
MAX_PERIOD = 4096     # longer cycles reach the think cap without a loop verdict
EVERY = 64            # check cadence in tokens
KEY = 16              # suffix length used to find candidate periods
CANDIDATES = 8        # most recent earlier occurrences of the suffix tried as periods

GUARD_BY = "loop_guard"


class LoopGuard:
    def __init__(self, window=WINDOW, match=MATCH, reps=REPS, max_period=MAX_PERIOD, min_tokens=MIN_TOKENS,
                 every=EVERY):
        self.window, self.match, self.reps, self.max_period = window, match, reps, max_period
        self.min_tokens, self.every = max(min_tokens, window), every
        self.ids = []
        self.where = {}   # KEY-token tuple -> list of end positions (exclusive) where it occurred
        self.verdict = None  # (period, match fraction, tokens) once fired

    def feed(self, token):
        """Add one reasoning token. True when the guard fires on this token (only once per guard)."""
        ids = self.ids
        ids.append(token)
        n = len(ids)
        if n >= KEY:
            key = tuple(ids[n - KEY:n])
            seen = self.where.get(key)
            if seen is None:
                self.where[key] = [n]
            else:
                seen.append(n)
                if len(seen) > CANDIDATES * 4:
                    del seen[:len(seen) - CANDIDATES]
        if self.verdict is not None or n < self.min_tokens or n % self.every:
            return False
        found = self.check()
        if found is None:
            return False
        self.verdict = found
        return True

    def check(self):
        ids = self.ids
        n = len(ids)
        seen = self.where.get(tuple(ids[n - KEY:n]), ())
        best = None
        for end in reversed(seen[-CANDIDATES - 1:]):
            period = n - end
            if period <= 0:
                continue
            if period > self.max_period:
                break
            span = max(self.window, self.reps * period)
            if n < span + period:
                continue
            same = sum(a == b for a, b in zip(ids[n - span:n], ids[n - span - period:n - period]))
            fraction = same / span
            if fraction >= self.match and (best is None or fraction > best[1]):
                best = (period, round(fraction, 4), n)
                if fraction == 1.0:
                    break
        return best
