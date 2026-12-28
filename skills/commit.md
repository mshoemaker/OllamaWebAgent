---
description: Check the current git changes, then commit them with a clear message (never pushes)
when_to_use: only when the user asks to commit, or asks for a commit message
args: optional hint about the change, or 'message only'
---
Prepare a git commit for the current repo.
1. Run `git_status`, `git diff`, `git diff --staged`, and `git log --oneline -8` to see the changes and the message style used here. Read new untracked files too.
2. Stop and tell me before going on if you see: passwords, keys, tokens or `.env` files; build output, logs or large binaries; leftover debug code; or unrelated changes that belong in separate commits.
3. Write the message: a subject line under 72 characters that says what the change does, matching the style of recent commits. Add a short body only if the reason is not obvious.
4. If I asked for the message only, show it and stop. Otherwise stage the files by name (not `git add -A`), leaving out anything from step 2, and commit.
5. Run `git_status` again and report the commit hash and anything left uncommitted.

Never push, amend, or skip hooks unless I ask. If a hook fails, show me the output.
