"""Round-trip a trusted local plan without starting a compiler or driver."""
import hashlib
import json

import pytest

from gpuwm import kernel_aot as aot, kernel_pack, kernel_plan
from gpuwm.kernel_warm_pack import WarmImages
from tools.build_window_pack import build


def case(root):
    compiler = dict(kernel_pack.STANDARD_BUILDS[13])
    args = dict(source='extern "C" __global__ void window() {}',
                options=["-DLEVELS=49"], filename="window.cu", arch="device",
                cache_in_memory=False, method=None, name_expressions=None)
    doc = {"schema": kernel_plan.SCHEMA, "compiler": compiler, "entries": [
        {"arguments": args, "sha256": kernel_plan._key(args)}]}
    path = root / "plan.json"
    path.write_text(json.dumps(doc))
    image = b"\x7fELF" + b"fixture"
    ring = WarmImages(root, compiler, "", "120")
    ring.put(args, (image, None))
    ring.close()
    return compiler, args, image, path, ring.root


def test_exact_roundtrip_and_source_binding(tmp_path, monkeypatch):
    compiler, args, image, path, _ = case(tmp_path)
    data = tmp_path / "data"
    monkeypatch.setattr(aot, "DEFAULT_PACK", data / "kernel-pack.json")
    output = aot.unit_pack_path("windowed", compiler)
    assert build([path, path], cache_root=tmp_path, arch="sm_120", output=output) == 1
    pack = aot.Pack(path=output, identity=compiler)
    key = "nvrtc.raw." + aot.source_hash(args["source"])

    def select(**changed):
        request = {**args, **changed}
        return pack.select(key, request["source"], request["options"], "sm_120",
                           metadata=aot.raw_metadata(request))

    row, reason = select()
    assert not reason and pack.image(row) == image
    assert select(filename="other.cu")[0] is None
    assert select(options=["-DLEVELS=48"])[0] is None
    assert select(source=args["source"] + " ")[0] is None
    assert select(name_expressions=["window"])[0] is None
    assert aot.Pack(path=output, identity=kernel_pack.STANDARD_BUILDS[12]).reason


@pytest.mark.parametrize("fault", ["bad_plan", "bad_image", "absent", "different_arch"])
def test_failed_build_does_not_publish(tmp_path, fault):
    compiler, args, image, path, directory = case(tmp_path)
    output = tmp_path / "out.json"
    output.write_bytes(b"previous")
    if fault == "bad_plan":
        doc = json.loads(path.read_text())
        doc["entries"][0]["arguments"]["options"] = []
        path.write_text(json.dumps(doc))
    elif fault in ("bad_image", "absent"):
        file = directory / (hashlib.sha256(image).hexdigest() + ".cubin")
        if fault == "absent":
            file.unlink()
        else:
            file.write_bytes(b"\x7fELFwrong")
    with pytest.raises(ValueError):
        build([path], cache_root=tmp_path,
              arch="sm_89" if fault == "different_arch" else "sm_120", output=output)
    assert output.read_bytes() == b"previous"
