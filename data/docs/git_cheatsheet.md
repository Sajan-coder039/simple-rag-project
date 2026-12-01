# Git Cheatsheet

Quick commands I keep forgetting:

- Undo the last commit but keep changes staged: `git reset --soft HEAD~1`
- Search commit history for a deleted string: `git log -S "some_function" -p`
- Clean untracked files after checking with dry run: `git clean -fdn` then `git clean -fd`
- Rebase current feature branch onto latest main: `git fetch origin && git rebase origin/main`

If a rebase gets messy, `git rebase --abort` puts everything back how it was.
