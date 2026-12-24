# Security Overview

Unlike a static `.stl` or `.obj` mesh, a parametric CAD scene is a **Python script** that builds 3D geometry on the fly. Running an untrusted script from the internet without protection could read your personal files, connect to the internet, or launch programs on your computer.

AI-Toolkit CAD solves this automatically so **artists, makers, and engineers can safely open, tweak, and share parametric 3D scenes** without worrying about what's hidden inside.

---

## Three Layers of Protection

```mermaid
flowchart LR
    A["Scene / .cadpkg / 3D File"] --> B["1. Pre-Flight Inspection\n(Zero Code Execution)"]
    B --> C["2. Integrity & Signature Check\n(SHA-256 + Ed25519)"]
    C --> D["3. OS Kernel Sandbox\n(AppContainer / bwrap / Seatbelt)"]
    D --> E["3D Viewer & Export"]
```

1. **[OS Sandboxing](sandboxing.md)** — *Contains what a scene can do while running.*
   Every scene runs inside an isolated OS container (`1 scene = 1 worker`) with **no internet access**, **no access to your personal files**, **no ability to launch programs**, and automatic **RAM, CPU, and timeout caps**. Even native C/C++ DLLs cannot escape.
2. **[Pre-Flight Inspection & `.cadpkg`](packaging-and-inspection.md)** — *Checks a scene before a single line runs.*
   Before opening a `.cadpkg` or `.py` file, CAD inspects its file list, sizes, and Python code statically (without executing anything). Clean files open immediately with zero prompts; suspicious code triggers a clear warning with `[y]` open once, `[a]` always open until changed, or `[N]` cancel.
3. **[Signatures & Integrity Hashes](signatures.md)** — *Proves who created a package and that it wasn't tampered with.*
   Every `.cadpkg` stores SHA-256 hashes of all its scripts and assets, plus optional **Ed25519 cryptographic signatures** so creators and community libraries can sign their releases.

---

## Understanding Viewer Warnings & Badges at a Glance

The interactive 3D Viewer keeps your security state visible without getting in your way:

- **Foldable `Security & Signature` panel** *(Workspace & Files sidebar)*:
  - **`[VERIFIED SIGNATURE]`** *(green)* — Signed by an author or library in your trusted keyring, and every file's SHA-256 hash matches.
  - **`[SIGNED — UNKNOWN KEY]`** *(amber)* — Signed, but the signer's public key is not in your keyring yet.
  - **`[UNSIGNED]`** *(slate)* — Normal for your own local scripts and unsigned community files; still runs inside the OS sandbox.
  - **`[INVALID SIGNATURE]`** *(red)* — Forged or corrupted signature (blocked automatically).
- **Top-of-sidebar warning banner & `[UNSAFE MODE]` window title**:
  - Hidden during normal, fully isolated operation.
  - Appears automatically in amber/orange if full OS isolation is unavailable (e.g., a live folder on Google Drive `G:\`) or intentionally turned off (`--unsafe-no-sandbox`), with plain-English advice on what to avoid and how to fix it.

---

## In This Section

- **[OS Sandboxing & Resource Limits](sandboxing.md)** — How the OS container works, the 4 trust tiers, cloud drive limitations, and CPU/RAM/timeout controls.
- **[Packaging, `.cadignore` & Pre-Flight Inspection](packaging-and-inspection.md)** — Packing clean `.cadpkg` archives, excluding dev files with `.cadignore`, static AST scanning, and content-hashed approvals.
- **[Signatures, Hashes & Community Libraries](signatures.md)** — Plain-English guide to SHA-256 hashes, Ed25519 keys, signing your releases, trusting creators/libraries, and enforcing signed-only mode.
