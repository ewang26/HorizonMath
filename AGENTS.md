# Agent instructions

## Git identity

Commits and pull requests from cloud agents in this repository belong to Erik Wang's GitHub account, `ewang26`, and to nobody else.

Before creating a commit, set both the author and the committer:

```bash
git config user.name "ewang26"
git config user.email "erikw789@gmail.com"
```

Use that name and email for `GIT_AUTHOR_NAME`, `GIT_AUTHOR_EMAIL`, `GIT_COMMITTER_NAME`, and `GIT_COMMITTER_EMAIL` as well. Do not commit or push as Cursor Agent, `cursoragent@cursor.com`, or any other Cursor account. Do not add a `Co-authored-by` trailer for Cursor.

## Branch names

Name branches with a short descriptive name, such as `lean-formal-verification`. Do not prefix branch names with `cursor/`.
