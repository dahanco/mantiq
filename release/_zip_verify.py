import hashlib
import os
import zipfile

for name in ("Mantiq-Portable-CPU", "Mantiq-Portable-CUDA"):
    root = rf"C:\tmp4\dist\{name}"
    zpath = rf"C:\tmp4\dist\{name}.zip"
    z = zipfile.ZipFile(zpath)
    entries = z.namelist()
    dirs = [e for e in entries if e.endswith("/")]
    files = [e for e in entries if not e.endswith("/")]
    bad_sep = [e for e in entries if "\\" in e]
    bad_prefix = [e for e in entries if not e.startswith(name + "/")]
    # files on disk vs files in the zip
    disk = set()
    for dp, dn, fn in os.walk(root):
        dn[:] = [d for d in dn if d != "__pycache__"]
        for f in fn:
            disk.add(os.path.relpath(os.path.join(dp, f), root).replace("\\", "/"))
    inzip = {e[len(name) + 1:] for e in files}
    print(f"== {name}")
    print(f"   entries={len(entries)} files={len(files)} dirs={len(dirs)}")
    print(f"   backslash={len(bad_sep)} bad_prefix={len(bad_prefix)}")
    models_cfg = [e for e in entries if "/models_cfg/" in e or e.endswith("/models_cfg/")]
    # CUDA ships the bundled DF2P drafter pack (Fast Mode); no model configs, profiles or other packs.
    allowed_cfg = {
        name + "/models_cfg/",
        name + "/models_cfg/packs/",
        name + "/models_cfg/packs/dflash2-q4_0-sel4.pack",
    } if name.endswith("CUDA") else set()
    unexpected_cfg = [e for e in models_cfg if e not in allowed_cfg]
    print(f"   models_cfg_entries={len(models_cfg)}")
    if unexpected_cfg:
        print(f"   ERROR: portable package must not ship models_cfg: {unexpected_cfg[:5]}")
    print(f"   only-in-zip={sorted(inzip - disk)}")
    print(f"   only-on-disk={sorted(disk - inzip)}")
    version = z.read(name + "/VERSION").decode("utf-8").strip()
    print(f"   VERSION={version!r}")
    for key in ("mntq.py", "setup.py", "serve/server.py", "START-MNTQ.bat",
                "build-cpu/mntq-cpu.exe", "build-cpu/MNTQ-BUILD.json",
                "build/mntq.exe", "build/MNTQ-BUILD.json",
                "build-vision/bin/mntq-vision.exe", "build-vision/MNTQ-BUILD.json"):
        p = name + "/" + key
        print(f"   {key:<34} {'yes' if p in entries else '-'}")
    # the CUDA package ships a prebuilt vision encoder so pictures need no compile on a source-less download
    # (unified layout since 2.6.3: build/mntq-vision.exe beside the engine; build-vision/bin also accepted)
    if name.endswith("CUDA"):
        for key in ("build-vision/MNTQ-BUILD.json",):
            if name + "/" + key not in entries:
                print(f"   ERROR: CUDA package must ship {key} (pictures must not compile/fetch on a download)")
        if (name + "/build/mntq-vision.exe" not in entries
                and name + "/build-vision/bin/mntq-vision.exe" not in entries):
            print("   ERROR: CUDA package must ship mntq-vision.exe (build/ unified layout or build-vision/bin/)")
        if name + "/build/qwen4-35b-vision-stub.gguf" in entries:
            print("   build/qwen4-35b-vision-stub.gguf yes (unified layout)")
    # embedded engine version must match the package's VERSION
    for exe in ("build-cpu/mntq-cpu.exe", "build/mntq.exe"):
        p = name + "/" + exe
        if p in entries:
            d = z.read(p)
            has = version.encode() in d
            print(f"   {exe}: size={len(d)} has{version}={has}")
            if not has:
                print(f"   ERROR: {exe} does not contain the declared version {version}")
    print("   sha256 =", hashlib.sha256(open(zpath, "rb").read()).hexdigest().upper())
    z.close()
