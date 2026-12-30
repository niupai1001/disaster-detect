"""Explicit experiment identity and strict encoder products."""

import hashlib
import json
from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from pd_here_stage73 import ROOT
from pd_here_stage76.model import Predictor76
from pd_here_stage77.model import Predictor77
from train_pd_here_stage77 import make_opt, seed

from . import SHA
from .entry import Bilinear, Packed
from .physics import Descriptor, FastDescriptor


@dataclass(frozen=True)
class RunSpec:
    entry_mode: str = "joint_observation_v2"
    physics_ver: str = "v2"
    source_time_mode: str = "none"
    target_scale_mode: str = "balanced_v2"
    arm: str = "f"
    self_distill: bool = True
    optim: tuple = (3e-5, 2e-4)
    seed: int = 73
    budget: int = 4000
    execution: str = "dense"

    cross_loss_mode: str = "student_t"

    def __post_init__(self):
        if self.entry_mode == "stage76_legacy":
            if (
                self.physics_ver,
                self.source_time_mode,
                self.target_scale_mode,
                self.execution,
            ) != ("v1", "none", "legacy_v1", "dense"):
                raise ValueError(self)
        elif (
            self.entry_mode not in ("joint_observation_v1", "joint_observation_v2")
            or self.physics_ver != "v2"
            or self.cross_loss_mode != "student_t"
        ):
            raise ValueError(self)
        if (
            self.cross_loss_mode not in ("student_t", "huber_unc")
            or self.source_time_mode not in ("none", "full")
            or self.target_scale_mode not in ("legacy_v1", "balanced_v2")
            or self.arm not in ("u", "i", "f")
            or self.execution not in ("dense", "bucket", "axes", "both")
            or type(self.optim) != tuple
            or len(self.optim) != 2
            or min(self.optim) <= 0
            or self.budget <= 0
            or self.budget % 250
            or type(self.self_distill) != bool
        ):
            raise ValueError(self)


STAGE76 = RunSpec(
    entry_mode="stage76_legacy", physics_ver="v1", target_scale_mode="legacy_v1"
)


LEGACY = RunSpec(
    entry_mode="joint_observation_v1",
    source_time_mode="full",
    target_scale_mode="legacy_v1",
)


def build(spec, pretrained=True):
    if pretrained:
        seed()
        torch.manual_seed(spec.seed)
    if spec.entry_mode == "stage76_legacy":
        net = Predictor76(pretrained=pretrained, s=0.15, arm=spec.arm)
        net.spec = spec
        net.entry_mode = spec.entry_mode
        return net.initialize() if pretrained else net
    net = Predictor77(pretrained=pretrained, arm=spec.arm)
    net.spec = spec
    enc = net.encoder
    net.entry_mode = spec.entry_mode
    if spec.entry_mode == "joint_observation_v2":
        enc.entry = Bilinear()
        if pretrained:
            state = torch.load(
                ROOT
                / "weights/pd_here_s60/swin_base_patch4_window7_224_22k/official.pth",
                map_location="cpu",
                weights_only=False,
            )
            enc.entry.init_swin(state.get("model", state))
    else:
        with torch.random.fork_rng(devices=[]):
            entry = Packed()
        entry.load_state_dict(enc.entry.state_dict())
        enc.entry = entry
    enc.entry.source_time = spec.source_time_mode == "full"
    enc.entry.bucket = spec.execution in ("bucket", "both")
    if spec.execution in ("axes", "both"):
        for obj in (enc.entry, net.head):
            obj.physics = Descriptor(obj.physics)
    else:
        for obj in (enc.entry, net.head):
            obj.physics = FastDescriptor(obj.physics)
    net.teacher = deepcopy(enc).requires_grad_(False).eval()
    return net


def groups(net, spec):
    opt = make_opt(net, *spec.optim)
    params = [id(p) for g in opt.param_groups for p in g["params"]]
    assert len(params) == len(set(params)) and set(params) == {
        id(p) for k, p in net.named_parameters() if not k.startswith("teacher.")
    }
    return opt


def identity():
    h = hashlib.sha256(SHA.encode())
    from train_pd_here_stage77 import identity as legacy_identity

    h.update(legacy_identity().encode())
    for f in sorted(Path(__file__).parent.glob("*.py")):
        h.update(f.read_bytes())
    return h.hexdigest()


def config(spec):
    fields = asdict(spec)
    if spec.entry_mode != "stage76_legacy":
        del fields["cross_loss_mode"]
    return fields


def signature(spec):
    return hashlib.sha256(
        json.dumps(config(spec), sort_keys=True).encode() + SHA.encode()
    ).hexdigest()


def save(net, folder, step, tag=None):
    folder.mkdir(exist_ok=True, parents=True)
    tag = tag or ("last" if step else "ep00")
    for kind, enc in [("online", net.encoder), ("ema", net.teacher)]:
        path = folder / f"{kind}_{tag}.pt"
        tmp = path.with_suffix(".tmp")
        torch.save(
            {
                "format": "pd_here",
                "schema": 1,
                "spec": config(net.spec),
                "product": path.stem,
                "step": step,
                "panel_sha": SHA,
                "signature": signature(net.spec),
                "model": enc.state_dict(),
            },
            tmp,
        )
        tmp.replace(path)
    return path


def load_encoder(path, device="cuda"):
    ck = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if (
        not isinstance(ck, dict)
        or type(ck.get("schema")) is not int
        or type(ck.get("step")) is not int
        or ck["step"] < 0
        or not isinstance(ck.get("product"), str)
        or (ck.get("format"), ck.get("schema"), ck.get("panel_sha"))
        != ("pd_here", 1, SHA)
        or not ck["product"].startswith(("online_", "ema_"))
    ):
        raise ValueError("unknown encoder schema")
    spec = RunSpec(**ck["spec"])
    if ck["step"] > spec.budget or signature(spec) != ck["signature"]:
        raise ValueError("invalid signature")
    with torch.random.fork_rng(devices=[]):
        enc = build(spec, False).encoder
    enc.load_state_dict(ck["model"], strict=True)
    return enc.eval().requires_grad_(False).to(device), ck
