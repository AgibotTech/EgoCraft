# Copyright 2026 The EgoCraft Authors. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""WebSocket policy server.

    python -m egocraft.serving.server --checkpoint outputs/egocraft/checkpoints/0100000/pretrained

Protocol (msgpack with NumPy arrays): on connect the server sends its metadata. Each
request holds ``prompt``, ``state`` (dataset layout), ``observation.images.<camera>``
as ``(T, H, W, 3)`` uint8 frames at the history offsets, and optionally ``noise_seed``.
The reply is ``{"actions": (chunk_size, dim), "infer_ms": float}``.
"""

from __future__ import annotations

import argparse
import json
import logging
import time

import numpy as np
import torch

from . import msgpack_numpy
from .policy import EgoCraftPolicy

logger = logging.getLogger("egocraft.server")


def serve(policy: EgoCraftPolicy, host: str, port: int) -> None:
    from websockets.sync.server import serve as ws_serve

    config = policy.model.config
    metadata = {
        "num_arms": policy.embodiment.num_arms,
        "effector_dim": policy.embodiment.effector_dim,
        "cameras": list(policy.embodiment.cameras),
        "observation_history_offsets": list(config.observation_history_offsets),
        "chunk_size": config.chunk_size,
        "n_action_steps": config.n_action_steps,
        "num_inference_steps": config.num_inference_steps,
        "image_resolution": list(config.image_resolution),
    }

    def handle(websocket) -> None:
        websocket.send(msgpack_numpy.packb(metadata))
        for message in websocket:
            try:
                request = msgpack_numpy.unpackb(message)
                frames = {
                    camera: np.asarray(request[f"observation.images.{camera}"], dtype=np.uint8)
                    for camera in policy.embodiment.cameras
                }
                generator_seed = request.get("noise_seed")
                noise = None
                if generator_seed is not None:
                    generator = torch.Generator().manual_seed(int(generator_seed) % 2**63)
                    noise = torch.randn((config.chunk_size, config.action_dim), generator=generator)
                start = time.perf_counter()
                actions = policy.predict(frames, np.asarray(request["state"]), str(request["prompt"]), noise=noise)
                reply = {"actions": actions.astype(np.float32), "infer_ms": (time.perf_counter() - start) * 1e3}
                websocket.send(msgpack_numpy.packb(reply))
            except Exception as error:  # noqa: BLE001
                logger.exception("Request failed")
                websocket.send(f"error: {error}")

    with ws_serve(handle, host, port, compression=None, max_size=None) as server:
        logger.info("Serving on ws://%s:%d %s", host, port, json.dumps(metadata))
        server.serve_forever()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True, help="A pretrained/ directory written by training.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    policy = EgoCraftPolicy.from_pretrained(args.checkpoint, device=args.device)
    serve(policy, args.host, args.port)


if __name__ == "__main__":
    main()
