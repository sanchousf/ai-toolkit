# Scene Caching & Performance

CAD scenes benefit from **three layers of caching** — two that happen automatically and one opt-in disk+memory cache for heavy procedural geometry:

1. **Automatic Scene Model Caching (`BaseScene.get_model()` ↔ `self.model`)**:
    - The 3D viewport calls `scene.get_model()` on every render frame (~60 FPS).
    - `BaseScene.get_model()` automatically checks `self.model` and returns the cached evaluation in $O(1)$ time without re-running `construct_model()`.
    - Always initialize `self.model = self.construct_model()` inside `__init__()` (after `super().__init__()`), and only update `self.model` when a parameter actually changes (e.g., via `SceneUI` parameter binding or `ui.async_button(..., action=self.construct_model)`).
    - If you must override `get_model()` (for dynamic dispatch or specialized behavior), you are responsible for caching the evaluated result in `self.model` manually.

2. **Automatic OpenGL VBO Caching (`is_animated`)**:
    - For stationary scenes, the viewer caches uploaded GPU vertex buffers (VBOs) and only re-uploads geometry when a UI callback or live reload marks the model dirty.
    - If your scene animates transforms continuously over time, set `is_animated = True` on your scene (see [Animated Scenes](animation.md)).

3. **Explicit Two-Tier Scoped Geometry Memoization (`@memoize_geometry`, `self.memoize()`, `GeometryCache`)**:
    - Heavy procedural geometry (high-poly `tessellate()` + `displace()`, dense `SDFGroup` meshing, or multi-step CSG booleans) can take several seconds to compute.
    - `cad.scene.cache` provides a **pickle-free two-tier cache** (**in-memory** + **scoped binary `.npz` files** validated with `allow_pickle=False`) with automatic LRU quota eviction:
        - **Trusted Project Folders:** `<project>/.cad/cache/` (persists across sessions and can be bundled with `cad project pack --include-cache`).
        - **Packaged `.cadpkg`:** Read-only prepacked `.cad/cache/` inside the package + an isolated ephemeral session cache so switching scenes or tweaking sliders never regenerates unchanged parts.
        - **Standalone `.py` / `push_code`:** Isolated ephemeral per-session cache (never touches a global host cache).
        - **Direct Python API (unsandboxed):** Defaults to `CADPaths.home_cache_dir()` (`~/.cad/cache/`).

## How `@memoize_geometry` Cache Keys Work

`@memoize_geometry(key=None, version=1, cache_dir=None)` builds a deterministic SHA-256 cache key from:

- The function's qualified name, `version`, and optional `key`.
- All **primitive arguments** (`int`, `float`, `bool`, `str`, `list`, `tuple`, `dict`, `np.ndarray`).
- **File paths** (`Path` / existing file `str`): inside a sandboxed project or `.cadpkg`, hashes **`(relative_path, file_sha256)`** so prepacked caches built on one machine hit 100% on another machine regardless of extraction path or timestamps.
- For methods on a class: public (non-`_`) attributes on `self`.

!!! warning "What Is NOT Hashed"
    `@memoize_geometry` does **not** hash the Python source code inside the function body, module-level global variables, or internal attributes of arbitrary custom objects (like a `PerlinNoise` instance). Always pass explicit scalar/file parameters and bump `version=` whenever you change the geometry code!

---

## Good Practices

1. **Let `BaseScene.get_model()` serve your cached `self.model` automatically**:

    ```python
    from cad.scene import CadScene, BoxModel, CylinderModel

    class FastScene(CadScene):
        name = "Fast Cached Scene"

        def __init__(self):
            super().__init__()
            self.width = 50.0
            # Build once in __init__ -> BaseScene.get_model() returns self.model at 60 FPS
            self.model = self.construct_model()

        def construct_model(self):
            return BoxModel(self.width, 30.0, 10.0).difference(CylinderModel(5.0, 15.0))
    ```

2. **Clone repeated identical parts** instead of running CSG booleans $N$ times, and cache geometry separately from view-only layout toggles (e.g., *Assembled* vs. *Print Bed*):

    ```python
    proto_peg = CylinderModel(4.0, 15.0).difference(CylinderModel(1.5, 20.0))
    pegs = [proto_peg.copy().translate(x * 15.0, 0.0, 0.0) for x in range(6)]
    ```

3. **Cache expensive individual `MeshObject` / `CADPart` builders with explicit primitive arguments** and keep the top-level `ObjectGroup` assembly uncached so every part stays selectable and tweaking one part doesn't rebuild the others:

    ```python
    from cad.scene import CadScene, ObjectGroup
    from cad.scene.cache import memoize_geometry
    from cad.core.noise_generator import FBMNoise, SimplexNoise
    from cad.core.presets import TerrainModel, RockModel


    @memoize_geometry(version=1)
    def build_terrain_deck(radius: float, noise_scale: float, seed: int):
        noise = FBMNoise(SimplexNoise(scale=noise_scale, seed=seed), octaves=4)
        return TerrainModel(noise=noise, radius=radius, base_thickness=6.0, height_scale=4.5, name="Deck")


    @memoize_geometry(version=1)
    def build_detailed_rock(radius: float, seed: int, max_edge: float):
        grain = FBMNoise(SimplexNoise(scale=4.0, seed=seed + 100), octaves=3)
        return (
            RockModel(radius=radius, seed=seed, name=f"Rock_{seed}")
            .tessellate(max_edge_length=max_edge)
            .displace(grain, amplitude=0.5, mapping="local")
        )


    class CachedDioramaScene(CadScene):
        name = "Cached Diorama"

        def __init__(self):
            super().__init__()
            self.rock_z = 8.0
            self.model = self.construct_model()

        def construct_model(self):
            # Heavy parts come straight from cache (<15 ms) when their params don't change!
            deck = build_terrain_deck(radius=55.0, noise_scale=24.0, seed=7)
            rock = build_detailed_rock(radius=14.0, seed=3, max_edge=1.2)
            # Fast transform/assembly runs live without invalidating the heavy mesh cache
            rock = rock.copy().translate(18.0, -10.0, self.rock_z)
            return ObjectGroup([deck, rock], name="Diorama")
    ```

    ![Procedural terrain deck and displaced rocks cached individually with @memoize_geometry](../../images/features/presets_terrain_rocks.png)

4. **Bump `version=` whenever you change the algorithm** inside a cached function:

    ```python
    @memoize_geometry(version=2)  # Bumped from 1 -> 2 after changing fillet/displace math
    def build_detailed_rock(radius: float, seed: int, max_edge: float):
        ...
    ```

5. **Clear the cache programmatically** if you ever want a clean rebuild:

    ```python
    from cad.scene.cache import GeometryCache
    GeometryCache.get_default().clear()
    ```

---

## Bad Practices (Common Pitfalls)

- **Bad: Bypassing automatic `BaseScene.get_model()` caching**

    ```python
    class SlowScene(CadScene):
        # BAD 1: Missing __init__ / self.model = self.construct_model()
        # BAD 2: Overriding get_model() to call construct_model() on every frame (1–3 FPS!)
        def get_model(self):
            return self.construct_model()

        def construct_model(self):
            return BoxModel(40, 40, 20).difference(CylinderModel(8, 30))
    ```

    **Fix**: Initialize `self.model = self.construct_model()` in `__init__` (after `super().__init__()`) and let `BaseScene.get_model()` return `self.model` automatically.

- **Bad: Animating transforms without setting `is_animated = True`**

    ```python
    class FrozenAnimScene(CadScene):
        # BAD: Viewer caches OpenGL VBOs for stationary scenes; updates won't render every frame
        def get_model(self):
            self.part.rotation = (0, 0, time.time() * 30)
            return self.part
    ```

    **Fix**: Set `is_animated = True` on the scene (or toggle `self.is_animated`).

- **Bad: Passing opaque objects or relying on module globals instead of explicit parameters**

    ```python
    HEIGHT_SCALE = 5.0  # Changing this global will NOT invalidate the cache!

    @memoize_geometry(version=1)
    def build_bad_terrain(noise_obj):  # PerlinNoise(scale=10) and PerlinNoise(scale=30) hash identically!
        return TerrainModel(noise=noise_obj, radius=50.0, height_scale=HEIGHT_SCALE)
    ```

    **Fix**: Pass `noise_scale: float, seed: int, height_scale: float` as explicit arguments and construct `PerlinNoise` inside the cached function.

- **Bad: Caching `construct_model()` when it returns an `ObjectGroup`**

    ```python
    # BAD: GeometryCache stores a single CADPart (vertices + faces), flattening ObjectGroup hierarchy & per-part colors
    @memoize_geometry(version=1)
    def construct_model(self):
        return ObjectGroup([part_a, part_b])
    ```

    **Fix**: Cache `build_part_a(...)` and `build_part_b(...)` separately, and return `ObjectGroup([part_a, part_b])` from `construct_model()`.

- **Bad: Mutating a cached `MeshObject` in place**

    ```python
    rock = build_detailed_rock(14.0, seed=3, max_edge=1.2)
    rock.translate(10, 0, 0)  # BAD: mutates the in-memory cached instance; next reload shifts it again!
    ```

    **Fix**: Call `rock.copy().translate(10, 0, 0)` (or pass position as a parameter).

- **Bad: Caching trivial primitives**

    ```python
    # BAD: Disk NPZ lookup/serialization is slower than creating a 12-triangle BoxModel
    @memoize_geometry(version=1)
    def make_box(w: float, d: float, h: float):
        return BoxModel(w, d, h)
    ```

    **Fix**: Reserve `@memoize_geometry` for genuinely expensive operations (multi-second CSG, SDF meshing, high-poly tessellation/displacement, or cavity solidification).
