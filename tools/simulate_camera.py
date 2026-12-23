"""Pretend to be a CCTV camera: loops a video file over RTSP on this computer. Needs ffmpeg.
python tools/simulate_camera.py video.mp4   ->   rtsp://127.0.0.1:8554/any-name   (every viewer gets its own stream)"""
import argparse, socket, socketserver, subprocess, threading

SDP = "v=0\r\no=- 0 0 IN IP4 127.0.0.1\r\ns=camera\r\nt=0 0\r\nm=video 0 RTP/AVP 96\r\na=rtpmap:96 H264/90000\r\na=fmtp:96 packetization-mode=1\r\na=control:video\r\n"


class Viewer(socketserver.StreamRequestHandler):
    def next_request(self):
        """Next RTSP request as (method, sequence number), or None when the viewer has left."""
        while line := self.rfile.readline().decode(errors="ignore"):
            if " RTSP/" not in line: continue
            seq = "0"
            while head := self.rfile.readline().decode(errors="ignore").strip():
                if head.lower().startswith("cseq:"): seq = head[5:].strip()
            return line.split()[0], seq

    def handle(self):
        rtp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        rtp.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 << 20)
        rtp.bind(("127.0.0.1", 0)); rtp.settimeout(10)
        extra = {"OPTIONS": "Public: OPTIONS, DESCRIBE, SETUP, PLAY\r\n", "SETUP": "Transport: RTP/AVP/TCP;unicast;interleaved=0-1\r\n",
                 "DESCRIBE": f"Content-Type: application/sdp\r\nContent-Length: {len(SDP)}\r\n"}
        while got := self.next_request():
            method, seq = got
            self.wfile.write(f"RTSP/1.0 200 OK\r\nCSeq: {seq}\r\nSession: 1\r\n{extra.get(method, '')}\r\n{SDP if method == 'DESCRIBE' else ''}".encode())
            if method == "PLAY": return self.play(rtp)

    def play(self, rtp):
        codec = ["copy", "-bsf:v", "h264_mp4toannexb"] if o.copy else ["libx264", "-preset", "ultrafast", "-tune", "zerolatency", "-g", "30", "-pix_fmt", "yuv420p"]
        # The second output is thrown away here. Its pipe breaks if this program is killed, which makes ffmpeg stop too.
        ff = subprocess.Popen(["ffmpeg", "-v", "error", "-re", "-stream_loop", "-1", "-i", o.video, "-an", "-c:v", *codec, "-payload_type", "96",
                               "-f", "rtp", f"rtp://127.0.0.1:{rtp.getsockname()[1]}?pkt_size=1300",
                               "-an", "-c:v", "copy", "-f", "matroska", "-flush_packets", "1", "-"], stdout=subprocess.PIPE)
        threading.Thread(target=lambda: all(iter(lambda: ff.stdout.read(65536), b"")), daemon=True).start()
        try:
            while True:
                d = rtp.recv(65535)
                self.wfile.write(b"$\0" + len(d).to_bytes(2, "big") + d)
        except OSError: pass          # the viewer hung up
        finally: ff.kill()


class Server(socketserver.ThreadingTCPServer): daemon_threads = allow_reuse_address = True


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("video"); a.add_argument("--port", type=int, default=8554)
    a.add_argument("--copy", action="store_true", help="do not re-encode; for H.264 files only, uses far less CPU")
    o = a.parse_args()
    print(f"rtsp://127.0.0.1:{o.port}/camera", flush=True)
    Server(("127.0.0.1", o.port), Viewer).serve_forever()
