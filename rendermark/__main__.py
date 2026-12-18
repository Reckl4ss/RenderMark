"""Render a local HTML sample or decode a fixed-speed MP4 with the hybrid receiver."""

import argparse
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    render = commands.add_parser("render", help="Render a six-second 720p RGB master at 30 fps")
    render.add_argument("html", type=Path)
    render.add_argument("output", type=Path)
    render.add_argument("--payload", required=True, help="32-bit identifier in hexadecimal")
    decode = commands.add_parser("decode", help="Report the raw payload, winning branch and score")
    decode.add_argument("video", type=Path)
    args = parser.parse_args()
    key = os.environ.get("RENDERMARK_KEY")
    if not key:
        parser.error("Set RENDERMARK_KEY for both commands")

    from .codec import bits_to_bytes, bytes_to_bits
    from .hybrid_v7 import extract_and_decode_hybrid_v7, render_html_hybrid
    from .packet import MultiBitPacketConfig
    from .renderer import decode_mp4_to_frames

    if args.command == "render":
        if args.output.exists():
            parser.error("Choose a new output file")
        try:
            payload = bytes.fromhex(args.payload)
        except ValueError:
            parser.error("Expected eight hexadecimal digits")
        if len(payload) != 4:
            parser.error("Expected eight hexadecimal digits")
        cfg = MultiBitPacketConfig(key=key, duration_sec=6)
        route, _ = render_html_hybrid(args.html, cfg, bytes_to_bits(payload), args.output)
        print(f"route={route.mode} payload={payload.hex()} output={args.output}")
    else:
        frames, fps = decode_mp4_to_frames(args.video)
        cfg = MultiBitPacketConfig(key=key, duration_sec=len(frames) / fps,
                                   height=frames.shape[1], width=frames.shape[2])
        result = extract_and_decode_hybrid_v7(frames, fps, cfg)
        decoded = bits_to_bytes(result.decoded_bits).hex()
        print(f"branch={result.selected_branch} payload={decoded} score={result.z_unified:.12f}")


if __name__ == "__main__":
    main()
