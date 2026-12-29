# Security Policy

## Supported Versions

| Version | Supported |
|---|---|
| `2.x` | Yes |
| `< 2.0` | No |

## Reporting a Vulnerability

Please **do not** report security vulnerabilities through public GitHub issues.

Instead, report them privately via [GitHub Security Advisories](https://github.com/PL-play/power-loop-ts/security/advisories/new) on `PL-play/power-loop-ts`. Include:

- Affected version(s) and Node.js version
- Clear reproduction steps or a minimal proof of concept
- Potential impact (e.g., command policy bypass, secret redaction leak, SQL injection, cross-tenant authorization issue)

We aim to acknowledge reports within 72 hours and coordinate a fix and disclosure timeline with you.

## Security Design Notes

- **Shell Execution**: The built-in `bash` tool enforces `command_policy` / `command_rules`, but host applications running untrusted prompts should always execute shell tools inside an OS/container sandbox (e.g., gVisor, Firecracker, or locked-down container).
- **Secret Redaction**: `src/contrib/redact.ts` scrubs known secret key names and token patterns before truncation; hosts should still avoid placing long-lived credentials in plain prompt text.
- **Test Database Guard**: `assertTestDsn()` refuses to run destructive test fixtures against non-SQLite database names not ending in `_test`.
