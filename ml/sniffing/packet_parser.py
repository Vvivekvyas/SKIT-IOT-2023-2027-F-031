"""
Packet Parser for Network Header Decoding.
Extracts IPv4, TCP, and UDP headers from raw network frames.

Author: Nancy (Machine Learning & ML Backend Lead)
"""
import socket
import struct
from typing import Dict, Optional


class RawPacketHeader:
    """Represents decoded layer-3 and layer-4 network packet metadata."""

    def __init__(
        self,
        src_ip: str,
        dst_ip: str,
        src_port: int,
        dst_port: int,
        protocol: int,
        payload_len: int,
        header_len: int,
        flags: Dict[str, int],
        window_size: int,
        timestamp: float,
    ):
        self.src_ip = src_ip
        self.dst_ip = dst_ip
        self.src_port = src_port
        self.dst_port = dst_port
        self.protocol = protocol
        self.payload_len = payload_len
        self.header_len = header_len
        self.flags = flags
        self.window_size = window_size
        self.timestamp = timestamp


class PacketParser:
    """Parses raw byte frames into structured RawPacketHeader records."""

    @staticmethod
    def parse_ipv4(raw_bytes: bytes, capture_time: float) -> Optional[RawPacketHeader]:
        """Decodes raw IPv4 packets with TCP or UDP payloads."""
        if len(raw_bytes) < 20:
            return None

        # Unpack IPv4 Header
        v_ihl, tos, tot_len, ident, flags_frag, ttl, proto, checksum, s_ip, d_ip = struct.unpack("!BBHHHBBH4s4s", raw_bytes[:20])
        ihl = (v_ihl & 0x0F) * 4
        src_ip = socket.inet_ntoa(s_ip)
        dst_ip = socket.inet_ntoa(d_ip)

        flags = {"FIN": 0, "SYN": 0, "RST": 0, "PSH": 0, "ACK": 0, "URG": 0}
        src_port, dst_port, win_size, l4_hdr_len = 0, 0, -1, 0

        # Protocol 6 = TCP
        if proto == 6 and len(raw_bytes) >= ihl + 20:
            tcp_raw = raw_bytes[ihl:ihl + 20]
            src_port, dst_port, seq, ack, offset_flags, win_size = struct.unpack("!HHLLHH", tcp_raw[:16])
            l4_hdr_len = ((offset_flags >> 12) & 0x0F) * 4
            flag_byte = offset_flags & 0x3F
            flags["FIN"] = (flag_byte >> 0) & 1
            flags["SYN"] = (flag_byte >> 1) & 1
            flags["RST"] = (flag_byte >> 2) & 1
            flags["PSH"] = (flag_byte >> 3) & 1
            flags["ACK"] = (flag_byte >> 4) & 1
            flags["URG"] = (flag_byte >> 5) & 1

        # Protocol 17 = UDP
        elif proto == 17 and len(raw_bytes) >= ihl + 8:
            src_port, dst_port, udp_len, _ = struct.unpack("!HHHH", raw_bytes[ihl:ihl + 8])
            l4_hdr_len = 8

        payload_len = max(tot_len - ihl - l4_hdr_len, 0)
        return RawPacketHeader(
            src_ip=src_ip,
            dst_ip=dst_ip,
            src_port=src_port,
            dst_port=dst_port,
            protocol=proto,
            payload_len=payload_len,
            header_len=ihl + l4_hdr_len,
            flags=flags,
            window_size=win_size,
            timestamp=capture_time,
        )
