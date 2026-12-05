"""
Unit Tests for Live Packet Parser and Flow Tracking.
Validates frame decoding, TCP flag extraction, and session timeouts.

Author: Nancy (Machine Learning & ML Backend Lead)
"""
import time
import pytest
from ml.sniffing.packet_parser import PacketParser, RawPacketHeader
from ml.sniffing.flow_tracker import FlowStateTracker, LiveFlowSession


def test_packet_parser_short_bytes():
    """Validates parser drops undersized non-IP frames cleanly."""
    assert PacketParser.parse_ipv4(b"short", time.time()) is None
    assert PacketParser.parse_ipv4(b"", time.time()) is None
    assert PacketParser.parse_ipv4(b"\x00" * 15, time.time()) is None


def test_packet_parser_tcp_flags():
    """Tests decoding of synthetic IPv4 + TCP frame with SYN flag."""
    # Synthetic 20-byte IP header + 20-byte TCP header
    ip_header = b"\x45\x00\x00\x28\x12\x34\x00\x00\x40\x06\x00\x00\xc0\xa8\x01\x0a\x08\x08\x08\x08"
    tcp_header = b"\xd4\x31\x00\x50\x00\x00\x00\x01\x00\x00\x00\x00\x50\x02\x72\x10\x00\x00\x00\x00"
    raw_packet = ip_header + tcp_header

    parsed = PacketParser.parse_ipv4(raw_packet, 1000.0)
    assert parsed is not None
    assert parsed.src_ip == "192.168.1.10"
    assert parsed.dst_ip == "8.8.8.8"
    assert parsed.src_port == 54321
    assert parsed.dst_port == 80
    assert parsed.protocol == 6
    assert parsed.flags["SYN"] == 1
    assert parsed.flags["ACK"] == 0
    assert parsed.flags["FIN"] == 0
    assert parsed.window_size == 29200


def test_flow_tracker_bidirectional_aggregation():
    """Verifies that reverse response packets append to backward sequence of active session."""
    tracker = FlowStateTracker(timeout_seconds=2.0)
    now = time.time()

    fwd_pkt = RawPacketHeader("10.0.0.1", "10.0.0.2", 1234, 80, 6, 100, 40, {"SYN": 1}, 65535, now)
    bwd_pkt = RawPacketHeader("10.0.0.2", "10.0.0.1", 80, 1234, 6, 200, 40, {"SYN": 1, "ACK": 1}, 65535, now + 0.1)

    tracker.process_packet(fwd_pkt)
    assert len(tracker.active_flows) == 1

    tracker.process_packet(bwd_pkt)
    assert len(tracker.active_flows) == 1

    key = ("10.0.0.1", "10.0.0.2", 1234, 80, 6)
    session = tracker.active_flows[key]
    assert len(session.fwd_packets) == 1
    assert len(session.bwd_packets) == 1
    assert session.last_seen == now + 0.1


def test_flow_tracker_expiration_pruning():
    """Verifies that timed-out flows are pruned and returned for inference."""
    tracker = FlowStateTracker(timeout_seconds=1.0)
    old_time = 1000.0
    pkt = RawPacketHeader("1.1.1.1", "2.2.2.2", 5000, 443, 6, 50, 40, {}, 1000, old_time)

    tracker.process_packet(pkt)
    assert len(tracker.active_flows) == 1

    # Prune at t = 1002.0 (2 seconds later > 1s timeout)
    expired = tracker.prune_expired(current_time=1002.0)
    assert len(expired) == 1
    assert len(tracker.active_flows) == 0
    assert expired[0].src_ip == "1.1.1.1"
    assert expired[0].dst_ip == "2.2.2.2"
