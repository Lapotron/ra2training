"""Local-only coordinator transport checks. All listeners use 127.0.0.1."""
from concurrent.futures import ThreadPoolExecutor
from email.message import Message
import io
from pathlib import Path
import os
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pool_wire as wire


LOCAL = "127.0.0.1"


class PoolWireTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.calls = []

    def echo(self,route,meta,body):
        self.calls.append(route)
        return dict(route=route,data=meta),body

    def start(self,callback=None):
        self.code = wire.create_identity(self.root)
        self.port = self.enterContext(wire.serve(self.root,LOCAL,0,callback or self.echo))

    def test_concurrent_roundtrip_no_proxy_and_stable_identity(self):
        self.start()
        self.assertTrue(self.code==wire.create_identity(self.root))
        self.assertGreater(self.port,0)
        data = b"\x00\xff"*200_000
        def send(route):
            meta = dict(worker="Ice \u96ea",value=2.5)
            reply,blob = wire.request(LOCAL,self.port,self.code,route,meta,data)
            self.assertEqual(reply,dict(route=route,data=meta))
            self.assertTrue(blob==data)
        env = {"HTTPS_PROXY":"http://127.0.0.1:1","NO_PROXY":""}
        with patch.dict(os.environ,env), ThreadPoolExecutor(max_workers=4) as executor:
            list(executor.map(send,sorted(wire.ROUTES)))
        self.assertCountEqual(self.calls,wire.ROUTES)
        self.assertEqual(wire.request(LOCAL,self.port,self.code,"lease",{})[1],b"")

    def test_simultaneous_lease_requests(self):
        self.start()
        def ask(i):
            metadata, _ = wire.request(LOCAL,self.port,self.code,"lease",dict(index=i))
            return metadata["data"]["index"]
        with ThreadPoolExecutor(max_workers=32) as executor:
            self.assertEqual(list(executor.map(ask,range(96))),list(range(96)))

    def test_pin_is_checked_before_authorization_and_secret_is_required(self):
        self.start()
        other = wire.create_identity(self.root/"other").split(".")
        version,pin,token = self.code.split(".")
        wrong_pin = ".".join((version,other[1],token))
        wrong_token = ".".join((version,pin,other[2]))
        with patch.object(wire.http.client.HTTPSConnection,"putrequest",
                          side_effect=AssertionError("Sent request before checking pin")):
            with self.assertRaisesRegex(wire.WireError,"certificate"):
                wire.request(LOCAL,self.port,wrong_pin,"lease",{})
        with self.assertRaisesRegex(wire.WireError,"HTTP 401"):
            wire.request(LOCAL,self.port,wrong_token,"result",{})
        with self.assertRaises(ValueError):
            wire.request(LOCAL,self.port,"bad","status",{})
        self.assertFalse(self.calls)

    def test_corrupt_identity_fails_closed(self):
        wire.create_identity(self.root)
        (self.root/"wire-identity"/"token").unlink()
        with self.assertRaises(wire.WireError):
            wire.create_identity(self.root)

    def test_addresses_without_binding(self):
        for host in (LOCAL,"10.0.8.2","192.168.0.7","172.16.5.9","172.31.255.3"):
            self.assertEqual(wire._address(host,0,listen=True),(host,0))
        for host in ("0.0.0.0","example.org","localhost","::1","172.32.0.1","8.8.8.8",
                     "127.1","169.254.0.2","224.0.0.1","127.0.0.1:8455"):
            with self.assertRaises(ValueError):
                wire._address(host,0,listen=True)
            with self.assertRaises(ValueError):
                wire._address(host,9872)
        for port in (-1,0,True,65536):
            with self.assertRaises(ValueError):
                wire._address(LOCAL,port)

    def test_wrong_route_bad_metadata_and_oversize_local_payload(self):
        self.start()
        with patch.object(wire,"MAX_BODY",7), patch.object(wire,"MAX_METADATA",18):
            with self.assertRaises(ValueError):
                wire.request(LOCAL,self.port,self.code,"../other",{})
            for meta,blob in (({},b"a"*8),({"key":"z"*10},b""),(["x"],b""),
                              ({"x":float("nan")},b"")):
                with self.assertRaises(ValueError):
                    wire.request(LOCAL,self.port,self.code,"result",meta,blob)
            self.assertFalse(self.calls)

    def test_peer_frame_limits_checked_before_read(self):
        self.assertEqual(wire.MAX_METADATA,65536)
        self.assertEqual(wire.MAX_BODY,64*1024**2)
        for size,meta,extra in (
                (wire.MAX_BODY+3,2,{}),(65537,65537,{}),(1,2,{}),(-1,2,{}),
                (2,2,{"Content-Length":"2"}),(2,2,{"Transfer-Encoding":"chunked"}),
                (2,2,{"Content-Encoding":"gzip"}),(2,2,{wire._META:"2"})):
            headers = Message()
            headers["Content-Length"] = str(size)
            headers[wire._META] = str(meta)
            for k,v in extra.items():
                headers[k]=v
            with io.BytesIO(b"{}") as stream:
                with self.assertRaises(ValueError):
                    wire._read(headers,stream)
                self.assertEqual(stream.tell(),0)

    def test_duplicate_fields_nonfinite_or_incomplete_frames_fail(self):
        for raw in (b'{"x":1,"x":2}',b'{"bad":NaN}',b'{"v":1e999}',b'[]',b'{}'):
            headers = Message()
            headers["Content-Length"]=str(len(raw)+1)
            headers[wire._META]=str(len(raw))
            with self.assertRaises(ValueError):
                wire._read(headers,io.BytesIO(raw if raw==b"{}" else raw+b"0"))

    def test_handler_failures_hide_details(self):
        def broken(route,meta,body):
            raise RuntimeError("local diagnostic")
        self.start(broken)
        with self.assertRaisesRegex(wire.WireError,"^Coordinator returned HTTP 500$"):
            wire.request(LOCAL,self.port,self.code,"status",{})


if __name__=="__main__":
    unittest.main()
