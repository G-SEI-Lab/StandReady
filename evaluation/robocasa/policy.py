"""RoboCasa observations and fixed-base manipulation with an external OpenPI policy."""

from contextlib import contextmanager
from typing import Any, Mapping

import numpy as np
from PIL import Image

from .scene import success

_IMAGE_KEYS = {
    "observation/image": "robot0_agentview_left_image",
    "observation/wrist_image": "robot0_eye_in_hand_image",
    "observation/right_image": "robot0_agentview_right_image",
}
_STATE_KEYS = (
    ("robot0_base_to_eef_pos", 3),
    ("robot0_base_to_eef_quat", 4),
    ("robot0_base_pos", 3),
    ("robot0_base_quat", 4),
    ("robot0_gripper_qpos", 2),
)
_ACTION_DIM = 12
_FORCED_ARM_CONTROL_MODE = -1.0


def ensure_pi05_12d_actions(actions: np.ndarray) -> np.ndarray:
    """Normalize OpenPI RoboCasa actions to the local 12-D action layout.

    Fixed-base policies return only arm (including gripper) actions. Expand
    those with zero base/torso motion and stationary arm control mode. Native
    12-D policy output is returned unchanged.
    """

    actions = np.asarray(actions)
    if actions.ndim != 2:
        raise RuntimeError(f"π0.5 actions must be a 2-D array, got {actions.shape}")

    if actions.shape[1] == _ACTION_DIM:
        return actions

    if actions.shape[1] == 7:
        fixed_base = np.zeros((actions.shape[0], 5), dtype=actions.dtype)
        fixed_base[:, -1] = _FORCED_ARM_CONTROL_MODE
        return np.concatenate((actions, fixed_base), axis=-1)

    raise RuntimeError(
        f"π0.5 actions must have shape (T, 7) or (T, {_ACTION_DIM}), got {actions.shape}"
    )


def _latest_value(value: Any, *, key: str) -> np.ndarray:
    """Get the current item from a FrameStack value or a single-frame value."""

    array = np.asarray(value)
    if array.ndim == 0:
        raise ValueError(f"Observation {key!r} must be an array, got a scalar")
    # FrameStack prepends exactly one temporal dimension. Keep this loop
    # tolerant of a leading singleton batch dimension in diagnostic callers.
    while array.ndim > 3:
        array = array[-1]
    return array


def _image_to_hwc_uint8(value: Any, *, key: str) -> np.ndarray:
    """Convert the current RoboMimic image to contiguous HWC uint8.

    The local environment has already vertically flipped the raw renderer
    output and converted it to CHW float in [0, 1]. This function reverses only
    the layout/range conversion; it intentionally performs no further flip or
    rotation.
    """

    image = _latest_value(value, key=key)
    if image.ndim != 3:
        raise ValueError(
            f"Observation {key!r} must resolve to a 3-D image, got shape {image.shape}"
        )

    if image.shape[-1] in (1, 3, 4):
        pass  # HWC already.
    elif image.shape[0] in (1, 3, 4):
        image = np.moveaxis(image, 0, -1)
    else:
        raise ValueError(
            f"Observation {key!r} must be HWC or CHW with 1/3/4 channels, got shape {image.shape}"
        )

    if image.shape[-1] != 3:
        raise ValueError(
            f"Observation {key!r} must have three RGB channels, got shape {image.shape}"
        )
    if not np.isfinite(image).all():
        raise ValueError(f"Observation {key!r} contains non-finite pixels")

    if image.dtype != np.uint8:
        image = image.astype(np.float32, copy=False)
        if image.max(initial=0.0) <= 1.0:
            image = image * 255.0
        image = np.clip(image, 0.0, 255.0).astype(np.uint8)
    return np.ascontiguousarray(image)


def resize_with_pad(image: np.ndarray, height: int, width: int) -> np.ndarray:
    """Match OpenPI's PIL-based ``resize_with_pad`` for one HWC RGB image."""

    if height <= 0 or width <= 0:
        raise ValueError(f"resize dimensions must be positive, got {(height, width)}")
    if image.shape == (height, width, 3):
        return np.ascontiguousarray(image)

    source_height, source_width = image.shape[:2]
    ratio = max(source_width / width, source_height / height)
    resized_height = int(source_height / ratio)
    resized_width = int(source_width / ratio)
    resampling = getattr(Image, "Resampling", Image).BILINEAR
    resized = Image.fromarray(image).resize((resized_width, resized_height), resample=resampling)
    canvas = Image.new("RGB", (width, height), 0)
    canvas.paste(
        resized,
        ((width - resized_width) // 2, (height - resized_height) // 2),
    )
    return np.ascontiguousarray(np.asarray(canvas, dtype=np.uint8))


def _state_component(value: Any, *, key: str, expected_dim: int) -> np.ndarray:
    """Extract one current low-dimensional state component as float32."""

    component = np.asarray(value)
    if component.ndim >= 2:
        component = component[-1]
    component = component.reshape(-1)
    if component.size != expected_dim:
        raise ValueError(
            f"Observation {key!r} must have {expected_dim} values, got shape {np.asarray(value).shape}"
        )
    if not np.isfinite(component).all():
        raise ValueError(f"Observation {key!r} contains non-finite values")
    return component.astype(np.float32, copy=False)


def build_pi05_observation(
    observation: Mapping[str, Any],
    prompt: str,
    *,
    resize_size: int = 224,
) -> dict[str, Any]:
    """Build the exact RoboCasa π0.5 request mapping from local observations."""

    if not isinstance(observation, Mapping):
        raise TypeError("observation must be a mapping")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("π0.5 requires a non-empty RoboCasa task-description prompt")

    payload: dict[str, Any] = {}
    for payload_key, local_key in _IMAGE_KEYS.items():
        if local_key not in observation:
            raise KeyError(f"Missing required π0.5 camera observation {local_key!r}")
        image = _image_to_hwc_uint8(observation[local_key], key=local_key)
        payload[payload_key] = resize_with_pad(image, resize_size, resize_size)

    state_parts = []
    for local_key, dim in _STATE_KEYS:
        if local_key not in observation:
            raise KeyError(f"Missing required π0.5 state observation {local_key!r}")
        state_parts.append(
            _state_component(observation[local_key], key=local_key, expected_dim=dim)
        )
    payload["observation/state"] = np.ascontiguousarray(
        np.concatenate(state_parts), dtype=np.float32
    )
    payload["prompt"] = prompt.strip()
    return payload


def encode_array(value):
    """Encode the numeric arrays in an OpenPI observation."""
    if not isinstance(value, np.ndarray) or value.dtype.kind not in "uif":
        raise TypeError("Expected a numeric observation array")
    return {
        b"__ndarray__": True,
        b"shape": value.shape,
        b"dtype": value.dtype.str,
        b"data": value.tobytes(),
    }


def decode_actions(value):
    if isinstance(value, list):
        return np.asarray(value, dtype=np.float32)
    if not value.get(b"__ndarray__"):
        raise ValueError("Expected an OpenPI action array")
    dtype = np.dtype(value[b"dtype"])
    if dtype.kind != "f":
        raise ValueError("Expected floating point actions")
    return np.frombuffer(value[b"data"], dtype=dtype).reshape(value[b"shape"])


@contextmanager
def connect_policy(url):
    import msgpack
    from websockets.sync.client import connect

    with connect(
        url, compression=None, max_size=16 * 1024 * 1024, open_timeout=60, ping_interval=None
    ) as socket:
        metadata = msgpack.unpackb(socket.recv(timeout=60))
        if metadata.get("state_dim", 16) != 16 or metadata.get("output_action_dim", 12) not in (
            7,
            12,
        ):
            raise ValueError("Expected a RoboCasa policy with 16 state values and 7 or 12 actions")
        packer = msgpack.Packer(default=encode_array)

        def infer(payload):
            socket.send(packer.pack(payload))
            response = socket.recv(timeout=180)
            if isinstance(response, str):
                raise RuntimeError(response)
            return decode_actions(msgpack.unpackb(response)["actions"])

        yield infer


def rollout(env, infer, horizon):
    if success(env.env):
        raise RuntimeError("Task already solved before the first action")
    steps = 0
    while steps < horizon:
        payload = build_pi05_observation(env.get_observation(), env._ep_lang_str)
        chunk = ensure_pi05_12d_actions(infer(payload))
        if len(chunk) < 5 or not np.isfinite(chunk).all():
            raise ValueError("Expected at least five finite actions")
        for action in chunk[: min(5, horizon - steps)]:
            command = action.astype(np.float32, copy=True)
            command[7:11] = 0
            command[11] = -1
            _, _, done, info = env.step(command)
            steps += 1
            passed = info["is_success"]["task"]
            if passed or done:
                return passed, steps
    return False, steps
