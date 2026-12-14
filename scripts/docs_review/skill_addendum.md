## Working rules (B3b3)

1. **Write the comparison down.** Whenever you read a default, limit, flag, or behavior in code or
   config that a changed doc also describes, write one line in your reasoning before moving on:
   `doc <file:line> says X; code <file:line> says Y; match / MISMATCH`. Do this for every
   parameter the PR's code diff changes and for every value a changed doc states, including
   unchanged doc tables and lists that describe a parameter the PR changed. A MISMATCH is a
   finding candidate; verify it, then report it.

2. **Read both sides of a grep.** When a search for an identifier returns hits in both
   documentation and code (the tool marks this), open the doc line and the code definition and
   do the comparison in rule 1 before searching for anything else.

3. **Breadth first, and stop digging.** First make one quick pass over every checkable fact you
   extracted, so each gets at least one lookup. Then go deep on the most suspicious ones. Spend at
   most three tool turns on any single question (for example whether an error message exists, or
   how one value is routed). If it is still undecided, write it down as unresolved and move on;
   only come back if turns remain after every fact has been checked.

4. **Stale text caused by this PR may be reported (narrow exception).** This overrides "Only
   anchor findings on lines this PR adds or changes" above, and only in this case: an unchanged
   doc line states a value or behavior of a parameter, flag, default, file or link that THIS PR's
   own diff changes, and the doc line is now wrong. Anchor the finding on that unchanged line,
   start the claim with "Stale after this PR:", and cite the PR's diff change as evidence
   (evidence_file_path must be a file this PR changes). Do NOT report problems in unchanged text
   that this PR's diff did not cause, even if they are real: they are out of scope.
