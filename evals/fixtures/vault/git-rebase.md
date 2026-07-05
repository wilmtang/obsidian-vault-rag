# Git Rebase

Rebasing replays your commits on top of another base commit, producing a linear
history instead of a merge commit. `git rebase main` moves the current branch's
commits so they start from the tip of `main`.

Interactive rebase, `git rebase -i`, opens an editor listing the commits in range.
There you can **squash** several commits into one, reword messages, drop commits, or
reorder them — the usual way to clean up a messy branch before opening a pull
request.

Because rebasing rewrites commit hashes, never rebase commits that have already been
pushed and shared; force-pushing a rewritten public branch breaks everyone else's
history. Merge, don't rebase, once history is shared.
