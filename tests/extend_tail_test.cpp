// Local (Halo-Management), ARCANE_HALO_EXTEND_TAIL: the state of a tail extension job (server/tool_tail.py) that stops
// at its first token. The real session and the real host cache, with the hooks of BatchPrefixCache (batched_serve.h
// Tail, Keep, Replaces, Release, Resume, Lookup) in miniature: those need a device.
// The sequence of the fault: a tool turn, its extension job, another session on the slot, the return.
#include "batch_mock_engine.h"
#include "../engine/serve/batch_conversation_cache.h"
#include "../engine/serve/extend_tail.h"
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <memory>
#include <numeric>

namespace {
using namespace arcane;
struct Snapshot { std::vector<int> hist; ConversationResume resume; };
constexpr int kStep = 32, kCore = 16;
constexpr size_t kEntry = 64;

std::vector<int> Tokens(int first, size_t count, int stride = 1) {
  std::vector<int> ids(count);
  for (size_t i = 0; i < count; ++i) ids[i] = (first + int(i) * stride) % 16;
  return ids;
}
std::vector<int> Join(std::vector<int> ids, const std::vector<int>& more) {
  ids.insert(ids.end(), more.begin(), more.end());
  return ids;
}

struct Worker {
  struct Held { std::vector<int> hist; ConversationResume state; bool trusted, guarded; StateTenant tenant; size_t prompt; bool extended; };
  struct Replaced { bool trusted; std::vector<int> dead; };
  MockEngine engine;
  BatchConversationCache<Snapshot> cache;
  BatchSession<MockEngine> session;
  std::map<std::pair<int, int>, std::vector<int>> buffers;
  std::map<int, Held> held;
  std::map<int, Replaced> replaced;
  std::map<int, bool> repeats;
  BatchExtendCounters count;
  std::vector<std::string> log;
  const bool checkpoints;
  Worker(bool on, int slots = 1, size_t entries = 8, bool with_checkpoints = true)
      : cache(kEntry * entries, {}, size_t(slots)),
        session((engine.prefill_rows = kStep, engine.context = 256, engine), slots), checkpoints(with_checkpoints) {
    count.on = on;
    session.SetCoreRows(kCore);
    session.SetSavePoints(0, 0);
    session.SetCacheHooks(Hooks());
  }
  static ConversationPolicy Policy(const StateTenant& tenant) {
    ConversationPolicy policy;
    policy.prefill_rows = kStep;
    policy.tenant = tenant;
    return policy;
  }
  bool Save(const Held& h, bool trusted, bool resident) {
    return cache.CaptureTail(h.hist, Policy(h.tenant), kEntry, uint64_t(9) << 30, [&] {
      assert(engine.histories[engine.selected] == h.hist);  // the slot still holds exactly these rows
      return std::make_shared<const Snapshot>(Snapshot{h.hist, h.state});
    }, trusted, h.guarded, resident, {}, {}, h.prompt, h.extended);
  }
  BatchRestore Moved(BatchRestore hit, const ConversationResume& resume) {
    hit.prompt = ConversationPromptTail(resume);
    if (hit.prompt) ++count.moved, count.moved_tokens += hit.tokens;
    return hit;
  }
  BatchCacheHooks Hooks() {
    BatchCacheHooks hooks;
    hooks.restore = [this](const ServeRequest& r) -> BatchRestore {
      const auto tail = r.cache_control == "auto" ? cache.FindTail(r.ids, Policy(r.tenant)) : nullptr;
      if (!tail) return 0;
      engine.histories[engine.selected] = tail->snapshot->hist;
      log.push_back("host " + std::to_string(tail->snapshot->hist.size()));
      return Moved({tail->snapshot->hist.size(), false, tail->snapshot->resume.replay, true, false, tail->guarded},
                   tail->snapshot->resume);
    };
    hooks.peek = [this](const ServeRequest& r) { return cache.PeekTail(r.ids, Policy(r.tenant)); };
    hooks.capture = [](const ServeRequest&, size_t) {};
    hooks.next_capture = [](const ServeRequest&, size_t) { return SIZE_MAX; };
    hooks.hold = [this](const ServeRequest* r) {
      if (!r) return;
      const int slot = engine.selected;
      replaced.erase(slot);
      repeats[slot] = false;
      if (!count.on || r->cache_tail != "extend") return;
      const bool own = held.contains(slot) && held.at(slot).tenant == r->tenant;
      const size_t size = own ? held.at(slot).hist.size() : 0, common = own ? CommonTokens(held.at(slot).hist, r->ids) : 0;
      repeats[slot] = ExtendRepeatsTail(common, size, cache.PeekTail(r->ids, Policy(r->tenant)), r->ids.size());
      if (own && common >= held.at(slot).prompt && common < size) replaced[slot] = {held.at(slot).trusted, held.at(slot).hist};
    };
    hooks.tail = [this](const ServeRequest& r, std::span<const int> generated, int pending,
                        BatchTailSource source) -> std::optional<BatchResident> {
      const bool extend = count.on && r.cache_tail == "extend" && !repeats[source.slot];
      const auto kept = ExtendTailState(engine.histories[engine.selected].size(), r.ids.size(), generated.size(),
                                              pending, extend);
      if (!kept) {
        log.push_back("skip " + std::to_string(r.ids.size()));
        return std::nullopt;
      }
      std::vector<int> hist(r.ids);
      hist.insert(hist.end(), generated.begin(), generated.end() - 1);
      engine.histories[source.slot].resize(kept->length);
      ConversationResume state;
      state.length = kept->length;
      const bool prompt = extend && generated.size() == 1, guarded = r.cache_tail != "auto";
      bool trusted = source.replayed && (!guarded || source.guarded);
      if (!prompt) state.next_id = generated.back();
      if (prompt) {
        const auto old = replaced.contains(source.slot) ? std::optional(replaced.at(source.slot)) : std::nullopt;
        replaced.erase(source.slot);
        trusted = trusted || (old && old->trusted);
        if (old && cache.Retire(old->dead, Policy(r.tenant))) log.push_back("retire");
        ++count.kept;
      }
      const Held h{hist, state, trusted, guarded, r.tenant, r.ids.size(), prompt};
      if (!prompt) Save(h, trusted, true);
      cache.SetResident(source.slot, hist, 0, Policy(r.tenant));
      held.insert_or_assign(source.slot, h);
      log.push_back((prompt ? "keep " : "tail ") + std::to_string(hist.size()) + " trusted=" + std::to_string(trusted));
      return BatchResident{hist.size(), 0, guarded, prompt};
    };
    hooks.resume = [this](const ServeRequest& r, BatchResident resident) -> BatchRestore {
      cache.Touch(r.ids, Policy(r.tenant));
      log.push_back("slot " + std::to_string(resident.length));
      BatchRestore hit{resident.length, false, resident.replay, true, true, resident.guarded};
      hit.prompt = resident.prompt;
      return hit;
    };
    hooks.resume_host = [this](const ServeRequest& r, BatchResident resident) {
      const auto [length, replay] = cache.PeekTailState(r.ids, Policy(r.tenant));
      return length && HostTailFirst(length, replay, resident);
    };
    hooks.release = [this](int slot, bool resumed) {
      cache.ClearResident(slot);
      if (!held.contains(slot)) return;
      const Held h = held.at(slot);
      held.erase(slot);
      if (h.extended && resumed) {
        ++count.slot;
        return;
      }
      if (cache.HoldsTail(h.hist, Policy(h.tenant), 0)) return;
      const bool saved = Save(h, h.trusted || resumed, false);
      if (h.extended) ++(saved ? count.saved : count.lost), count.bytes += saved ? kEntry : 0;
      log.push_back("release " + std::to_string(h.hist.size()) + (saved ? " host" : std::string(" ") + cache.LastRefusal()));
    };
    if (!checkpoints) return hooks;
    hooks.checkpoint_save = [this](int slot, int index) { buffers[{slot, index}] = engine.histories[slot]; };
    hooks.checkpoint_load = [this](int slot, int index, const SlotCheckpoint& point) {
      const auto& stream = engine.histories[slot];
      assert(buffers.at({slot, index}) == point.hist && stream.size() >= point.hist.size() &&
             std::equal(point.hist.begin(), point.hist.end(), stream.begin()));
      engine.histories[slot] = point.hist;
      log.push_back("load " + std::to_string(point.hist.size()));
    };
    return hooks;
  }
  struct Result { std::vector<int> out, chunks; BatchEvent done; };
  Result Run(uint64_t id, const ServeRequest& r) {
    Result result;
    engine.chunks.clear();
    auto events = session.Open(id, r);
    for (;;) {
      for (const auto& event : events) {
        if (event.token) result.out.push_back(*event.token);
        if (event.done) {
          result.done = event;
          result.chunks = engine.chunks;
          return result;
        }
      }
      events = session.Step({id});
    }
  }
  bool Logged(const std::string& line) const { return std::find(log.begin(), log.end(), line) != log.end(); }
};

ServeRequest Turn(std::vector<int> ids, int tokens = 4) {
  ServeRequest r = Request(1, tokens);
  r.ids = std::move(ids);
  r.cache_tail = "guard";
  return r;
}
// The extension job: it stops at its first token, as Qwen4 does after a closed message.
ServeRequest Job(std::vector<int> ids) {
  ServeRequest r = Turn(std::move(ids), 2);
  r.cache_tail = "extend";
  r.stop_ids = {(r.ids.back() + 1) % 16};
  return r;
}

const std::vector<int> kPrompt = Tokens(1, 40);
// The reply (2, 3, ... as the mock writes it) renders with another token inside: the history leaves the turn's tail.
std::vector<int> Rendered(size_t length) { return Join(Join(kPrompt, {(kPrompt.back() + 1) % 16, 5}), Tokens(3, length - 42, 5)); }
std::vector<int> Next(const std::vector<int>& history, size_t more = 20) { return Join(history, Tokens(7, more, 3)); }

Worker::Result Cold(const ServeRequest& r) {
  Worker fresh(false, 1, 8, false);
  return fresh.Run(1, r);
}

// Turn, extension job, another session on the only slot, return.
void TheFault() {
  for (const size_t length : {size_t(64), size_t(60), size_t(61)}) {  // on the core grid, on the 4-row grid, off it
    const auto history = Rendered(length);
    const auto next = Turn(Next(history));
    std::vector<std::vector<int>> outputs, chunks;
    for (const bool on : {false, true}) {
      Worker w(on);
      w.Run(1, Turn(kPrompt));
      const auto job = w.Run(2, Job(history));
      assert(job.out.size() == 1 && job.done.cached_tokens == 40);  // it resumed at the turn's prompt end
      assert(w.Logged(on ? "keep " + std::to_string(length) + " trusted=0" : "skip " + std::to_string(length)));
      w.Run(3, Turn(Tokens(9, 50, 7)));
      const auto back = w.Run(4, next);
      outputs.push_back(back.out);
      // Off: the return starts again. On: it resumes at the end of the history.
      assert(back.done.cached_tokens == (on ? length : 0));
      assert(w.count.kept == size_t(on) && w.count.saved == size_t(on) && w.count.moved == size_t(on));
      assert(w.count.moved_tokens == (on ? length : 0) && w.count.lost == 0 && w.count.slot == 0);
      if (on) chunks.push_back(back.chunks);
    }
    // Not taken: the turn resumes from the slot's End point, with and without the switch.
    for (const bool on : {false, true}) {
      Worker w(on);
      w.Run(1, Turn(kPrompt));
      w.Run(2, Job(history));
      const auto entries = w.cache.Status().entries;
      w.log.clear();
      const auto back = w.Run(4, next);
      if (on) assert(w.log.front() == "load " + std::to_string(length));  // nothing is released to the host
      assert(w.Logged("load " + std::to_string(length)) && back.done.cached_tokens == length);
      assert(back.done.checkpoint_resume && !back.done.slot_resume);
      assert(w.count.slot == size_t(on) && w.count.bytes == 0);                // no host copy of the kept state
      assert(w.cache.Status().entries <= entries + 1);                          // only the new turn's own tail
      outputs.push_back(back.out);
      chunks.push_back(back.chunks);
    }
    // No checkpoint buffers: the slot's own state serves.
    {
      Worker w(true, 1, 8, false);
      w.Run(1, Turn(kPrompt));
      w.Run(2, Job(history));
      const auto back = w.Run(4, next);
      assert(back.done.slot_resume && back.done.cached_tokens == length && w.count.slot == 1);
      outputs.push_back(back.out);
      chunks.push_back(back.chunks);
    }
    // The same rows in the same calls from the host copy, the End point and the slot; the same output everywhere.
    for (const auto& c : chunks) assert(c == chunks.front());
    assert((chunks.front().front() < 0) == (length % 4 == 0));  // bulk rows first, or the small-row head
    outputs.push_back(Cold(next).out);
    for (const auto& out : outputs) assert(out == outputs.front());
  }
}

// Two slots: the slot of a kept extension is not an empty one, so a third session takes the older slot.
void SlotChoice() {
  const auto history = Rendered(64);
  for (const bool on : {false, true}) {
    Worker w(on, 2);
    w.Run(1, Turn(Tokens(9, 50, 7)));  // session B, slot 0
    w.Run(2, Turn(kPrompt));           // session A, slot 1
    w.Run(3, Job(history));
    w.Run(4, Turn(Tokens(4, 50, 9)));  // session C
    const auto back = w.Run(5, Turn(Next(history)));
    assert(back.done.cached_tokens == (on ? 64 : 0) && w.count.slot == size_t(on) && w.count.saved == 0);
  }
}

// A job that repeats the whole old tail (the reply renders as it was written) changes nothing: with the switch on and off
// the same resume points, rows, cached states and outputs, whether the slot or the host holds the tail, and whether another
// session takes the slot before the return. The same holds for a job that leaves the tail when no session takes the slot.
void SamePoint() {
  assert(ExtendRepeatsTail(43, 43, 0, 45) && !ExtendRepeatsTail(42, 43, 0, 45) && !ExtendRepeatsTail(0, 0, 0, 45));
  assert(ExtendRepeatsTail(0, 0, 43, 45) && ExtendRepeatsTail(40, 43, 37, 45) && !ExtendRepeatsTail(0, 0, 36, 45));
  for (const bool whole : {true, false})
    for (const bool moved : {false, true})      // another session takes the slot before the job
      for (const bool taken : {false, true}) {  // and before the return
        if (!whole && (moved || taken)) continue;
        std::vector<std::vector<int>> outputs, chunks;
        std::vector<std::vector<size_t>> cached;
        std::vector<std::vector<std::string>> logs;
        std::vector<size_t> entries;
        for (const bool on : {false, true}) {
          Worker w(on);
          std::vector<size_t> points;
          const auto turn = w.Run(1, Turn(kPrompt));
          assert(w.Logged("tail 43 trusted=0"));
          const auto history = whole ? Join(Join(kPrompt, turn.out), {9}) : Rendered(64);  // 45: the tail and two tokens
          if (moved) w.Run(2, Turn(Tokens(9, 50, 7)));
          points.push_back(w.Run(3, Job(history)).done.cached_tokens);
          if (taken) w.Run(4, Turn(Tokens(4, 50, 9)));
          const auto back = w.Run(5, Turn(Next(history)));
          points.push_back(back.done.cached_tokens);
          if (whole) {
            assert(w.count.kept == 0 && w.Logged("skip 45") && points[0] == 43 && points[1] == (taken ? 43 : 45));
            logs.push_back(w.log);
          } else {
            assert(w.count.kept == size_t(on) && points[1] == 64);
          }
          cached.push_back(points);
          outputs.push_back(back.out);
          chunks.push_back(back.chunks);
          entries.push_back(whole ? w.cache.Status().entries : 0);
        }
        assert(cached[0] == cached[1] && outputs[0] == outputs[1] && chunks[0] == chunks[1] && entries[0] == entries[1]);
        if (whole) assert(logs[0] == logs[1]);
      }
}

// The kept state takes the place of the turn's own tail, with its trust; it takes no room from a state that waits.
void Memory() {
  const auto history = Rendered(64);
  {
    Worker w(true);
    w.Run(1, Turn(kPrompt));
    assert(w.cache.Status().entries == 1);  // the turn's tail
    w.Run(2, Job(history));
    assert(w.Logged("retire") && w.cache.Status().entries == 1);
    // The next turn repeats the extension, so its tail is trusted; the extension of that turn inherits it.
    const auto second = w.Run(3, Turn(Next(history)));
    assert(w.log.back() == "tail 87 trusted=1");
    auto again = Join(Next(history), {second.out.front(), 0});
    again = Join(again, Tokens(2, 98 - again.size(), 3));
    w.Run(4, Job(again));
    assert(w.log.back() == "keep 98 trusted=1");
  }
  {
    // A full cache of live resume points: the kept state is refused and every other state stays.
    Worker w(true, 1, 2);
    const auto policy = Worker::Policy(kLocalTenant);
    std::vector<std::vector<int>> others;
    for (int i = 0; i < 2; ++i) {
      others.push_back(Tokens(8 + i, 33, 11));
      Worker::Held h{others.back(), {}, true, true, kLocalTenant, 33, false};
      h.state.length = 33, h.state.next_id = 1;
      w.engine.histories[0] = h.hist;
      assert(w.Save(h, true, false) && w.cache.FindTail(Join(h.hist, {1, 2}), policy));
    }
    w.Run(1, Turn(kPrompt));
    w.Run(2, Job(history));
    w.Run(3, Turn(Tokens(9, 50, 7)));
    assert(w.Logged("release 64 protected") && w.count.lost == 1 && w.count.bytes == 0);
    for (const auto& ids : others) assert(w.cache.HoldsTail(ids, policy, 0));
    assert(w.Run(4, Turn(Next(history))).done.cached_tokens == 0);  // as without the change
  }
  {
    // The session never returns: later turns push the copy out.
    Worker w(true, 1, 3);
    w.Run(1, Turn(kPrompt));
    w.Run(2, Job(history));
    for (int i = 0; i < 6; ++i) w.Run(uint64_t(3 + i), Turn(Tokens(i, 40 + size_t(i), 5 + 2 * (i % 3))));
    assert(w.count.saved == 1 && !w.cache.HoldsTail(history, Worker::Policy(kLocalTenant), 0));
  }
}

// Another tenant (a cache salt), a cancelled job, a bypass request and a job with more tokens.
void Guards() {
  const auto history = Rendered(64);
  const auto next = Turn(Next(history));
  {
    Worker w(true);
    w.Run(1, Turn(kPrompt));
    w.Run(2, Job(history));
    auto other = next;
    other.tenant[0] = other.tenant[0] + 1;
    assert(w.Run(3, other).done.cached_tokens == 0 && w.count.slot == 0);  // not from the slot
    assert(w.Run(4, Turn(Tokens(9, 50, 7))).done.cached_tokens == 0);
    other.tenant[0] = other.tenant[0] + 1;
    assert(w.Run(5, other).done.cached_tokens == 0 && w.count.moved == 0);  // nor from the host
    assert(w.Run(6, next).done.cached_tokens == 64 && w.count.moved == 1);
  }
  {
    // Cancelled after its open: it keeps nothing, and the retry of the turn still resumes at the turn's prompt end.
    Worker w(true);
    w.Run(1, Turn(kPrompt));
    w.session.Open(2, Job(history), true);
    w.session.Close(2);
    assert(w.count.kept == 0 && w.held.empty());
    assert(w.Run(3, next).done.cached_tokens == 40);
  }
  {
    auto job = Job(history);
    job.cache_control = "bypass";
    Worker w(true);
    w.Run(1, Turn(kPrompt));
    w.Run(2, job);
    assert(w.count.kept == 0);
  }
  {
    // A model that goes on after its first token leaves an ordinary tail, as before.
    auto job = Job(history);
    job.stop_ids.clear();
    Worker w(true);
    w.Run(1, Turn(kPrompt));
    const auto ran = w.Run(2, job);
    assert(ran.out.size() == 2 && w.count.kept == 0 && w.held.at(0).hist.size() == 65 && w.held.at(0).state.next_id >= 0);
    // Only a job that names itself keeps a one-token state.
    auto one = Job(history);
    one.cache_tail = "guard";
    Worker plain(true);
    plain.Run(1, one);
    assert(plain.Logged("skip 64") && plain.count.kept == 0);
  }
}

// The done event's counters: only with the switch on.
void Fields() {
  BatchCacheCounters counters;
  assert(BatchTierFields(counters).find("tail_extend") == std::string::npos);
  counters.extend = {true, 5, 3, 2, 1, 4096, 2, 120000};
  assert(BatchTierFields(counters).ends_with(
      ",\"tail_extend_kept\":5,\"tail_extend_slot\":3,\"tail_extend_saved\":2,\"tail_extend_lost\":1,"
      "\"tail_extend_bytes\":4096,\"tail_extend_moved\":2,\"tail_extend_moved_tokens\":120000"));
}
}  // namespace

int main() {
  TheFault();
  SlotChoice();
  SamePoint();
  Memory();
  Guards();
  Fields();
  std::puts("extend_tail_test passed");
}
