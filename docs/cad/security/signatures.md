# Signatures, Integrity Hashes & Community Libraries

## Hashes vs. Signatures (Plain-English Guide)

When you download a `.cadpkg` from the internet, two different security questions matter:

1. **"Was this file corrupted or partly altered?"** → Solved by **SHA-256 File Hashes**.
   - Think of a SHA-256 hash like a **unique digital fingerprint** of a file. Change even a single letter in `scenes/main.py` and the fingerprint changes completely.
   - Every `.cadpkg` automatically stores the SHA-256 hash of every `.py` script and asset in `manifest.json` (`file_hashes`), plus one combined fingerprint (`content_digest`).
   - `params.json` and `.cad/cache/` are intentionally **excluded** from `file_hashes`, so you can adjust sliders and save your favorite tweaks without breaking package integrity.
2. **"Who actually created this package, and did someone replace both the code AND the hashes?"** → Solved by **Ed25519 Cryptographic Signatures**.
   - Think of a signature like a **tamper-proof wax seal** made with a secret stamp (**private key**) that anyone can verify with a matching public stamp (**public key**).
   - You generate a keypair once:
     - **Private key (`.cadkey.json`)** — **Keep secret!** Only the creator (or community library server) has this. It produces a 64-byte mathematical proof (`signature.value`) for a package's exact `content_digest`.
     - **Public key (`.cadpub` / `cadpub1:...`)** — **Safe to share anywhere!** Recipients add it once to their keyring. Anyone with the public key can verify that the package truly came from you and wasn't modified after you signed it.
   - **One signature per release:** Everyone who downloads `my_robot_v1.cadpkg` gets the exact same signed file. If you publish `v2` with code changes, `content_digest` changes and `v2` gets a fresh signature.

!!! info "Zero External Dependencies"
    CAD implements standard **RFC 8032 Ed25519** in pure Python — no OpenSSL or extra packages required on Windows, Linux, or macOS.

---

## Creator Quickstart: Sign Your Packages in 2 Commands

```bash
# 1. Create your default signing keypair (one-time)
#    Saves ~/.cad/.cadkey.json (secret) + ~/.cad/.cadpub (shareable),
#    auto-trusts your own key locally, and prints your shareable cadpub1:... string.
cad trust new-signature --name "My Studio"

# 2. Pack and sign any project using your default key
cad project pack ./my_robot -o my_robot.cadpkg --sign
```

- Want a separate key file in a custom folder? Pass `--file`:
  ```bash
  cad trust new-signature --name "My Studio" --file ./keys/studio_key
  cad project pack ./my_robot -o my_robot.cadpkg --sign ./keys/studio_key
  ```
- If a key already exists at the target path, `new-signature` prints an error and asks `[y/N]` before overwriting (pass `--no-trust` if you don't want to add it to your local keyring).

---

## Recipient Quickstart: Verify Signed Packages

When you download a package from a creator or community library you trust:

```bash
# 1. Add their public key once (accepts a .cadpub file OR a raw cadpub1:... string)
cad trust key-add "My Studio" ./studio_key.cadpub
cad trust key-add "Community Library" cadpub1:11qYAYKxCrfVS_7TyWQHOg7hcvPapiMlrwIaaPcHURo

# 2. Inspect or open the package
cad project inspect my_robot.cadpkg
cad my_robot.cadpkg
```

- In the CLI, you'll see **`Integrity: VERIFIED | Signature: VERIFIED (trusted key: My Studio)`**.
- In the 3D Viewer, the foldable **`Security & Signature`** panel displays a bright green **`[VERIFIED SIGNATURE]`** card with the trusted signer's name.
- Manage your keyring anytime with `cad trust key-list` and `cad trust key-remove <name_or_key_id>`.

!!! tip "Why `key-add` asks for your own `<name>`"
    CAD always displays the local label *you* assigned in `cad trust key-add`, never trusting unverified author text inside an untrusted `.cadpkg`. An attacker cannot spoof `"Official Library"` unless they possess that library's secret private key.

---

## Hosting a Community Library & Enforcing Signed-Only Mode

The same signing system scales seamlessly from individual creators to a hosted community library:

1. **Server side:** Generate one library keypair (`cad trust keygen ./library_key --name "My CAD Library"`), keep `library_key.cadkey.json` secret on your build/review server, and publish `library_key.cadpub` (`cadpub1:...`) on your website.
2. **Review & sign:** When creators upload projects, run `cad project inspect <pkg> --json` and `cad check`, then pack/sign approved releases with `--sign ./library_key.cadkey.json`.
3. **User side:** Users run `cad trust key-add "My CAD Library" <cadpub1:...>` once, and every package from your library automatically displays **`[VERIFIED SIGNATURE]`**.

### Preventing Signature-Stripping Attacks (`--sandbox-require-signed`)

By default, unsigned `.cadpkg` files still run safely inside the OS sandbox (to avoid nagging artists on their own local projects). For studios, classrooms, or users who want to **block any unsigned or unknown-signer `.cadpkg`** — completely preventing signature-stripping attacks:

- **CLI flag:** `cad my_robot.cadpkg --sandbox-require-signed`
- **Persistent host setting:** Add `"require_signed_packages": true` to your host `sandbox.json` (or set `CAD_SANDBOX_REQUIRE_SIGNED=1`).

---

## Where Keys & Security Registries Are Stored

| Data | Default Location | Why |
| :--- | :--- | :--- |
| **Your personal signing keypair** (`.cadkey.json`, `.cadpub`) | `~/.cad/` (`C:\Users\<you>\.cad\`) | Directly visible in File Explorer/Finder, easy to back up, and preserved across Python/Store upgrades. |
| **Host security registries** (`trusted_keys.json`, `trusted_projects.json`, `approved_targets.json`, `sandbox.json`) | Windows: `%LOCALAPPDATA%\ai-toolkit\cad\`<br>Linux/macOS: `~/.config/ai-toolkit/cad/` | Host-owned app-data outside every project directory so untrusted projects can never read or alter them. |
