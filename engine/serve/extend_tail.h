// Local (Halo-Management), ARCANE_HALO_EXTEND_TAIL: the state of a tail extension job (server/tool_tail.py) that stopped at
// its first token (Qwen4 writes <|im_end|> after a closed message). These rules are here and not in conversation_resume.h:
// that file is a state-epoch source, and neither the stored format nor any stored byte changes.
#pragma once
#include "../runtime/conversation_resume.h"

namespace arcane {
// ConversationTailState, and with `extend` also the state of the prompt itself when one token was generated.
inline std::optional<ConversationTail> ExtendTailState(size_t length, size_t prompt, size_t generated, int replay,
                                                       bool extend) {
  if (!extend || generated != 1) return ConversationTailState(length, prompt, generated, replay);
  if (replay < 0) return std::nullopt;
  const int keep = ConversationRetainedRows(length, prompt, size_t(replay) + 1);
  if (!keep) return std::nullopt;
  return ConversationTail{prompt, keep - 1};
}
// Whether the job repeats the whole tail of the turn that it extends: the tail on its slot (`common` of its `held` tokens
// start the job), or a host tail (`host`: the longest one that the job repeats) that only the end of the message follows.
// The next turn then resumes from that tail, as without the switch, and the job keeps nothing: a state two tokens longer
// would save nothing and would move the resume point, which can change a greedy answer at a near tie.
inline constexpr size_t kExtendTailEnd = 8;
inline bool ExtendRepeatsTail(size_t common, size_t held, size_t host, size_t job) {
  return (held && common == held) || (host && host < job && job - host <= kExtendTailEnd);
}
// A kept prompt state holds no generated row, and its record says so: no next token. It is the state of an End
// checkpoint, so it resumes with that point's rows (BatchSession::PromptTailBulk).
inline bool ConversationPromptTail(const ConversationResume& resume) { return !resume.prompt_only && resume.next_id < 0; }
}  // namespace arcane
