# Repository security and recovery

## Change controls

Keep this repository public. The active main rules require a PR, resolved
threads and an up-to-date GitHub Actions check named unittest. There is no
bypass list. Zero required approvals is deliberate for a sole maintainer:
CODEOWNERS routes reviews, not authorization. Require independent approval
when a second trusted reviewer is available. Review workflow changes before
allowing runs from forks. Never give untrusted code write access or secrets.
Protect the check name when changing CI. The pre-modular parity checkout
must remain pinned to the reviewed commit.

Block force pushes and deletion on main, baseline/ and release/ branches.
Reject updates and deletion for v*, backup/ and baseline/ tags. These are
GitHub settings, not enforced by this file. They cannot prevent the owner
from changing rules or deleting the repository. Review rules, collaborators,
deploy keys, apps, active sessions and token scopes after access changes.
Use a passkey or hardware-backed second factor and store recovery codes offline.

Keep secret scanning and push protection on. Inspect CodeQL and Dependabot
alerts privately. Review dependency PRs and run parity checks before merging.
The Actions schedule does not pin or upgrade the unversioned scientific
requirements. Review those separately in a clean environment.

## Identity and signing

In each clone set user.useConfigOnly, user.name and user.email locally.
Use your verified GitHub email or your account's exact private noreply address.
Check git var GIT_AUTHOR_IDENT and git var GIT_COMMITTER_IDENT privately.
Local identity fields alone do not authenticate a contributor.

Register a dedicated signing public key under GitHub SSH and GPG keys.
Keep the private key outside the checkout, protected by a passphrase.
For SSH, once the signing identity is available in the agent:

```sh
git config --local gpg.format ssh
git config --local user.signingkey "$HOME/.ssh/speech_signing.pub"
git config --local commit.gpgsign true
```

Use the actual public key path. Verify a new signed branch commit on GitHub
before requiring signed commits. Check pending historical branches first;
do not rewrite commits to add signatures. A GitHub web signature does not
test a workstation signing key.

## Independent recovery

Back up local and hosted refs separately from trusted current clones.
Write only to a new private directory outside any checkout. Example for
one clone, with BACKUP_PARENT pointing to a trusted private destination:

```sh
set -eu
umask 077
dest=$(mktemp -d "${BACKUP_PARENT:?}/speech-XXXXXXXX")
git symbolic-ref HEAD > "$dest/head"
git show-ref --head > "$dest/refs"
git bundle create "$dest/repo.bundle" --all
git init --bare -q "$dest/check.git"
git -C "$dest/check.git" bundle verify "$dest/repo.bundle"
git -C "$dest/check.git" fetch --no-tags "$dest/repo.bundle" 'refs/*:refs/*'
git -C "$dest/check.git" symbolic-ref HEAD "$(cat "$dest/head")"
git -C "$dest/check.git" fsck --full --no-dangling
git -C "$dest/check.git" show-ref --head | cmp - "$dest/refs"
(cd "$dest" && shasum -a 256 repo.bundle head refs > SHA256SUMS)
```

Use an absolute destination and a branch checkout, not detached HEAD.
Keep a second encrypted copy on a separate device or approved service.
Test restoration periodically in a fresh directory. Bundles can contain
unpublished branches. Do not publish them or upload them to CI. They do not
back up ignored files, working changes, repository settings, PRs or issues.
Store authorized research data separately under its own access policy.
