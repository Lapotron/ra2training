"""Bounded, private HTTPS transport for the Ice training pool.

The join code is a bearer credential and the exact certificate pin. Keep it
and the coordinator's wire-identity directory private. A peer can call six
fixed routes. It cannot supply a URL, executable or command line.
"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import hashlib
import hmac
import http.client
from http.server import BaseHTTPRequestHandler
import ipaddress
import json
import math
from pathlib import Path
import re
import secrets
import shutil
import socketserver
import ssl
import subprocess
import tempfile
import threading


ROUTES = frozenset(("lease","renew","network","result","release","status"))
MAX_METADATA = 64 * 1024
MAX_BODY = 64 * 1024 * 1024
_NETWORKS = tuple(map(ipaddress.IPv4Network,
                      ("127.0.0.0/8","10.0.0.0/8","172.16.0.0/12","192.168.0.0/16")))
_META = "X-Ice-JSON-Length"


class WireError(RuntimeError):
    """Transport or authentication failure, with no credentials or peer text."""


def _address(host, port, *, listen=False):
    if not isinstance(host,str) or not any(ipaddress.IPv4Address(host) in net for net in _NETWORKS):
        raise ValueError("Use a literal loopback or private IPv4 address")
    if type(port) is not int or not (0 if listen else 1) <= port <= 65535:
        raise ValueError("Invalid pool port")
    return host, port


def _openssl():
    path = shutil.which("openssl")
    if path:
        return path
    git = shutil.which("git")
    if git:
        for prefix in Path(git).resolve().parents:
            candidate = prefix/"usr/bin/openssl.exe"
            if candidate.is_file():
                return str(candidate)
    raise WireError("The coordinator needs OpenSSL. Install Git for Windows or add openssl to PATH.")


def _generate(folder):
    # All arguments are fixed and local. This runs only during first setup.
    result = subprocess.run([_openssl(),"req","-new","-x509","-newkey","ec",
                             "-pkeyopt","ec_paramgen_curve:prime256v1","-nodes","-sha256",
                             "-days","3650","-subj","/CN=Ice Training Pool",
                             "-keyout","key.pem","-out","cert.pem"],
                            cwd=folder,stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,
                            stderr=subprocess.PIPE,timeout=60)
    if result.returncode:
        raise WireError("OpenSSL could not create the coordinator certificate")
    (folder/"token").write_text(secrets.token_hex(32),encoding="ascii")
    for name in ("key.pem","token"):
        (folder/name).chmod(0o600)


def _identity(root):
    folder = Path(root)/"wire-identity"
    if not folder.exists():
        folder.parent.mkdir(parents=True,exist_ok=True)
        # Publish only complete identities. Concurrent starts use the same one.
        with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
            stage = Path(tmp)/"new"
            stage.mkdir(mode=0o700)
            _generate(stage)
            try:
                stage.rename(folder)
            except OSError:
                if not folder.is_dir():
                    raise
    try:
        cert = folder/"cert.pem"
        token = (folder/"token").read_text(encoding="ascii")
        if not re.fullmatch("[0-9a-f]{64}",token):
            raise ValueError("Invalid secret")
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.minimum_version = ssl.TLSVersion.TLSv1_3
        ctx.load_cert_chain(cert,folder/"key.pem",password=b"")
        pin = hashlib.sha256(ssl.PEM_cert_to_DER_cert(cert.read_text("ascii"))).hexdigest()
        return ctx,pin,token
    except (OSError,ValueError) as exc:
        raise WireError("Incomplete coordinator identity. Restore the wire-identity directory.") from exc


def create_identity(root: Path) -> str:
    """Return a stable join code. Callers must never log it or put it in URLs."""
    _,pin,token = _identity(root)
    return f"ice1.{pin}.{token}"


def _encode(metadata, body):
    if not isinstance(metadata,dict) or not isinstance(body,bytes) or len(body)>MAX_BODY:
        raise ValueError("Expected a JSON object and at most 64 MiB of bytes")
    raw = json.dumps(metadata,separators=(",",":"),allow_nan=False,ensure_ascii=False).encode("utf-8")
    if len(raw)>MAX_METADATA:
        raise ValueError("Metadata exceeds 64 KiB")
    return raw


def _lengths(headers):
    def length(name):
        values = headers.get_all(name,[])
        if len(values)!=1 or not re.fullmatch("[0-9]{1,8}",values[0]):
            raise ValueError("Invalid length")
        return int(values[0])
    if "Transfer-Encoding" in headers or "Content-Encoding" in headers:
        raise ValueError("Encoded streams are unsupported")
    meta = length(_META)
    body = length("Content-Length")-meta
    if not 2<=meta<=MAX_METADATA or not 0<=body<=MAX_BODY:
        raise ValueError("Payload exceeds limits")
    return meta,body


def _number(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("Nonfinite metadata")
    return number


def _unique(pairs):
    obj = dict(pairs)
    if len(obj)!=len(pairs):
        raise ValueError("Duplicate metadata field")
    return obj


def _read(headers, stream):
    meta,length = _lengths(headers)
    raw = stream.read(meta)
    if len(raw)!=meta:
        raise ValueError("Incomplete metadata")
    data = json.loads(raw.decode("utf-8"),object_pairs_hook=_unique,parse_float=_number,parse_constant=_number)
    if not isinstance(data,dict):
        raise ValueError("Expected a metadata object")
    body = stream.read(length) if length else b""
    if len(body)!=length:
        raise ValueError("Incomplete body")
    return data,body


class _Message(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"  # one authenticated exchange per TLS connection

    def log_message(self,*args):
        pass  # Never log arbitrary request lines or header data.

    def do_POST(self):
        auth = self.headers.get_all("Authorization",[])
        if len(auth)!=1 or not hmac.compare_digest(auth[0].encode("latin1"),self.server.bearer):
            self.send_error(401)
            return
        route = self.path[1:]
        if route not in ROUTES or self.requestline.split()[1]!="/"+route:
            self.send_error(404)
            return
        try:
            meta,body = _read(self.headers,self.rfile)
        except (ValueError,RecursionError):
            self.send_error(400)
            return
        try:
            reply,blob = self.server.dispatch(route,meta,body)
            raw = _encode(reply,blob)
        except Exception:
            self.send_error(500)
            return
        self.send_response_only(200)
        self.send_header(_META,str(len(raw)))
        self.send_header("Content-Length",str(len(raw)+len(blob)))
        self.end_headers()
        self.wfile.write(raw)
        if blob:
            self.wfile.write(blob)


class _Server(socketserver.TCPServer):
    request_queue_size = 32

    def process_request(self,sock,address):
        # Handshakes happen in workers. Slow clients cannot block accept or
        # queue an unbounded number of 64 MiB requests.
        if not self.slots.acquire(blocking=False):
            sock.close()
            return
        self.pool.submit(self._exchange,sock,address)

    def _exchange(self,sock,address):
        try:
            with sock:
                sock.settimeout(10)
                with self.context.wrap_socket(sock,server_side=True) as tls:
                    tls.settimeout(90)
                    self.finish_request(tls,address)
        except (OSError,http.client.HTTPException):
            pass
        finally:
            self.slots.release()


@contextmanager
def serve(root,host,port,handler):
    """Start a private coordinator in the background and yield the actual port."""
    address = _address(host,port,listen=True)
    context,_,token = _identity(root)
    with ThreadPoolExecutor(max_workers=8) as pool, _Server(address,_Message) as server:
        server.context, server.bearer = context, b"Bearer "+token.encode("ascii")
        # A whole 32-game round can ask for leases together. Allow one
        # queued round of sockets, with only eight active body readers.
        server.pool, server.slots, server.dispatch = pool,threading.BoundedSemaphore(40),handler
        thread = threading.Thread(target=server.serve_forever,args=(.1,),daemon=True)
        thread.start()
        try:
            yield server.server_address[1]
        finally:
            server.shutdown()
            thread.join()


def request(host,port,join_code,route:str,metadata:dict,body:bytes=b"",timeout=90) -> tuple[dict,bytes]:
    """Send one direct request. No proxies, redirects, reconnects or retries."""
    _address(host,port)
    if route not in ROUTES:
        raise ValueError("Unknown coordinator route")
    key = re.fullmatch(r"ice1\.([a-f0-9]{64})\.([a-f0-9]{64})",join_code)
    if not key:
        raise ValueError("Invalid join code")
    raw = _encode(metadata,body)
    pin,token = key.groups()
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    context.minimum_version = ssl.TLSVersion.TLSv1_3
    # Trust is anchored in the exact DER certificate from the join code.
    # Check it before sending anything, including the bearer credential.
    context.check_hostname = False
    context.verify_mode = ssl.CERT_NONE
    conn = http.client.HTTPSConnection(host,port,timeout=timeout,context=context)
    conn.auto_open = 0
    try:
        conn.connect()
        actual = hashlib.sha256(conn.sock.getpeercert(binary_form=True)).hexdigest()
        if not hmac.compare_digest(actual,pin):
            raise WireError("Coordinator certificate differs from the join code")
        conn.putrequest("POST","/"+route,skip_accept_encoding=True)
        conn.putheader("Authorization","Bearer "+token)
        conn.putheader("Connection","close")
        conn.putheader(_META,str(len(raw)))
        conn.putheader("Content-Length",str(len(raw)+len(body)))
        conn.endheaders(raw)
        if body:
            conn.send(body)
        with conn.getresponse() as response:
            if response.status!=200:
                raise WireError(f"Coordinator returned HTTP {response.status}")
            return _read(response.headers,response)
    except (OSError,http.client.HTTPException,ValueError,RecursionError) as exc:
        raise WireError("Private coordinator exchange failed") from exc
    finally:
        conn.close()
