"""
Flow State Tracker for Live Network Stream Reassembly.
Maintains bi-directional connection states and emits completed flows.

Author: Nancy (Machine Learning & ML Backend Lead)
"""
import time
from typing import Dict, List, Optional, Tuple
from ml.sniffing.packet_parser import RawPacketHeader


class LiveFlowSession:
    """Maintains packet history and timing for a bidirectional 5-tuple flow."""

    def __init__(self, first_packet: RawPacketHeader):
        self.src_ip = first_packet.src_ip
        self.dst_ip = first_packet.dst_ip
        self.src_port = first_packet.src_port
        self.dst_port = first_packet.dst_port
        self.protocol = first_packet.protocol

        self.start_time = first_packet.timestamp
        self.last_seen = first_packet.timestamp
        self.fwd_packets: List[RawPacketHeader] = [first_packet]
        self.bwd_packets: List[RawPacketHeader] = []

    def update(self, packet: RawPacketHeader) -> None:
        """Appends packet to forward or backward sequence based on origin."""
        self.last_seen = packet.timestamp
        if packet.src_ip == self.src_ip and packet.src_port == self.src_port:
            self.fwd_packets.append(packet)
        else:
            self.bwd_packets.append(packet)

    def is_expired(self, current_time: float, timeout_seconds: float = 2.0) -> bool:
        """Flags flow completion based on inactivity timeout or TCP FIN/RST termination."""
        all_packets = self.fwd_packets + self.bwd_packets
        if all_packets:
            last_pkt = all_packets[-1]
            if last_pkt.flags.get("FIN", 0) == 1 or last_pkt.flags.get("RST", 0) == 1:
                return True
        return (current_time - self.last_seen) >= timeout_seconds


class FlowStateTracker:
    """Manages active concurrent network flow sessions."""

    def __init__(self, timeout_seconds: float = 2.0):
        self.timeout_seconds = timeout_seconds
        self.active_flows: Dict[Tuple[str, str, int, int, int], LiveFlowSession] = {}

    def process_packet(self, packet: RawPacketHeader) -> Optional[LiveFlowSession]:
        """Routes packet into existing session or initializes a new flow session."""
        fwd_key = (packet.src_ip, packet.dst_ip, packet.src_port, packet.dst_port, packet.protocol)
        bwd_key = (packet.dst_ip, packet.src_ip, packet.dst_port, packet.src_port, packet.protocol)

        if fwd_key in self.active_flows:
            session = self.active_flows[fwd_key]
            session.update(packet)
            return None
        elif bwd_key in self.active_flows:
            session = self.active_flows[bwd_key]
            session.update(packet)
            return None
        else:
            new_session = LiveFlowSession(packet)
            self.active_flows[fwd_key] = new_session
            return None

    def prune_expired(self, current_time: float) -> List[LiveFlowSession]:
        """Flushes completed or timed-out flow sessions for feature extraction."""
        completed = []
        expired_keys = []
        for key, session in self.active_flows.items():
            if session.is_expired(current_time, self.timeout_seconds):
                completed.append(session)
                expired_keys.append(key)
        for key in expired_keys:
            del self.active_flows[key]
        return completed
