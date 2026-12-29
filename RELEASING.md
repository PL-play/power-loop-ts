# Releasing `@power-loop/sdk`

Releases are automated by [.github/workflows/release.yml](.github/workflows/release.yml) with **npm provenance** and support for **npm OIDC Trusted Publishing** (recommended, zero secrets) or an `NPM_TOKEN` secret fallback.

## One-time setup (maintainers)

### Option A: npm OIDC Trusted Publishing (recommended)

1. On [npmjs.com package settings](https://www.npmjs.com/package/@power-loop/sdk/access), add a **Trusted Publisher** (GitHub Actions):
   - **Organization / user**: `PL-play`
   - **Repository**: `power-loop-ts`
   - **Workflow filename**: `release.yml`
   - **Environment name**: `npm`
2. In GitHub repository settings (**Settings → Environments**), create an environment named `npm`.

### Option B: `NPM_TOKEN` secret fallback

If you prefer token auth, create a granular npm access token with publish access to `@power-loop/sdk` and store it as an `NPM_TOKEN` secret inside the `npm` GitHub Environment. The workflow automatically uses it when set, or falls back to OIDC Trusted Publishing when unset.

## Dry-run before tagging

You can run the full lint, typecheck, build, test, tarball pack, and clean install smoke test at any time without publishing:

```bash
gh workflow run release.yml -R PL-play/power-loop-ts --ref main
```

Manual `workflow_dispatch` runs always execute in **dry-run** mode and skip npm publish and GitHub Release creation.

## Cutting a release

1. Bump `"version"` in [package.json](package.json) (`src/version.ts` reads `package.json` dynamically).
2. Move entries under `[Unreleased]` into a new `## [X.Y.Z] - YYYY-MM-DD` section in [CHANGELOG.md](CHANGELOG.md).
3. Commit and push to `main`, and wait for [ci.yml](.github/workflows/ci.yml) (including PostgreSQL 16 & MySQL 8.4 conformance) to pass.
4. Tag and push:

```bash
git tag vX.Y.Z
git push origin vX.Y.Z
```

5. The `Release` workflow automatically:
   - Verifies `git tag` matches `package.json` `version`,
   - Runs `lint`, `typecheck`, `build`, and `vitest` (including live TS ↔ Python interop),
   - Packs the tarball and smoke-tests both the ESM SDK import and the `power-loop` CLI in a fresh temporary install,
   - Publishes to npm with `--access public --provenance` (`--tag next` for prereleases, `--tag latest` otherwise),
   - Creates the GitHub Release attaching `.tgz`, `SHA256SUMS.txt`, and the extracted `CHANGELOG.md` notes.
