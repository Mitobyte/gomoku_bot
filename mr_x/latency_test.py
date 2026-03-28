#!/usr/bin/env python3
"""
Network latency test for Gomoku server WebSocket connection.
Measures round-trip times for ping/pong and authenticate flow.
Does NOT interfere with active games - only measures latency.
"""

import asyncio
import json
import statistics
import time
import sys

import websockets

SERVER_URL = "ws://108.81.9.145:10101/ws"
TOKEN = "33af32c6-f9c7-45ce-9b0d-f6219938eba0"
NUM_PINGS = 20


def percentile(data, p):
    """Calculate p-th percentile of sorted data."""
    sorted_data = sorted(data)
    k = (len(sorted_data) - 1) * (p / 100)
    f = int(k)
    c = f + 1
    if c >= len(sorted_data):
        return sorted_data[f]
    return sorted_data[f] + (k - f) * (sorted_data[c] - sorted_data[f])


def report_stats(label, latencies_ms):
    """Print statistics for a set of latency measurements."""
    print(f"\n{'=' * 60}")
    print(f"  {label}")
    print(f"{'=' * 60}")
    print(f"  Samples:  {len(latencies_ms)}")
    print(f"  Min:      {min(latencies_ms):.2f} ms")
    print(f"  Max:      {max(latencies_ms):.2f} ms")
    print(f"  Mean:     {statistics.mean(latencies_ms):.2f} ms")
    print(f"  Median:   {statistics.median(latencies_ms):.2f} ms")
    print(f"  Stdev:    {statistics.stdev(latencies_ms):.2f} ms" if len(latencies_ms) > 1 else "")
    print(f"  P95:      {percentile(latencies_ms, 95):.2f} ms")
    print(f"  P99:      {percentile(latencies_ms, 99):.2f} ms")
    print(f"  All:      {[f'{x:.1f}' for x in latencies_ms]}")


async def measure_connection_time():
    """Measure TCP+WS handshake time."""
    t0 = time.perf_counter()
    ws = await websockets.connect(SERVER_URL, max_size=10 * 1024 * 1024)
    t1 = time.perf_counter()
    connect_ms = (t1 - t0) * 1000
    await ws.close()
    return connect_ms


async def measure_auth_latency():
    """Measure authenticate -> authenticated round-trip."""
    ws = await websockets.connect(SERVER_URL, max_size=10 * 1024 * 1024)

    t0 = time.perf_counter()
    await ws.send(json.dumps({"type": "authenticate", "token": TOKEN}))

    # Wait for authenticated response
    while True:
        raw = await asyncio.wait_for(ws.recv(), timeout=10.0)
        msg = json.loads(raw)
        if msg.get("type") == "authenticated":
            t1 = time.perf_counter()
            break
        elif msg.get("type") == "error":
            print(f"  Auth error: {msg}")
            await ws.close()
            return None

    auth_ms = (t1 - t0) * 1000
    await ws.close()
    return auth_ms


async def measure_ping_pong_latencies():
    """
    Measure ping/pong round-trip latencies.

    Strategy: Connect, authenticate, then use WebSocket-level ping frames
    to measure true network RTT (these bypass application logic).
    Also measure application-level messages by sending list_lobby
    and timing the response.
    """
    ws = await websockets.connect(SERVER_URL, max_size=10 * 1024 * 1024, ping_interval=None)

    # Authenticate first
    await ws.send(json.dumps({"type": "authenticate", "token": TOKEN}))
    while True:
        raw = await asyncio.wait_for(ws.recv(), timeout=10.0)
        msg = json.loads(raw)
        if msg.get("type") == "authenticated":
            break

    # Drain any initial messages (lobby updates, etc.)
    try:
        while True:
            await asyncio.wait_for(ws.recv(), timeout=0.5)
    except asyncio.TimeoutError:
        pass

    # --- WebSocket-level ping/pong (protocol-level, most accurate RTT) ---
    ws_ping_latencies = []
    for i in range(NUM_PINGS):
        t0 = time.perf_counter()
        pong_waiter = await ws.ping()
        await asyncio.wait_for(pong_waiter, timeout=10.0)
        t1 = time.perf_counter()
        rtt_ms = (t1 - t0) * 1000
        ws_ping_latencies.append(rtt_ms)
        await asyncio.sleep(0.05)  # small gap between pings

    # --- Application-level round-trip (list_lobby request -> lobby_update response) ---
    app_latencies = []
    for i in range(NUM_PINGS):
        # Drain any pending messages first
        try:
            while True:
                await asyncio.wait_for(ws.recv(), timeout=0.1)
        except asyncio.TimeoutError:
            pass

        t0 = time.perf_counter()
        await ws.send(json.dumps({"type": "list_lobby"}))

        # Wait for lobby_update response
        while True:
            raw = await asyncio.wait_for(ws.recv(), timeout=10.0)
            msg = json.loads(raw)
            if msg.get("type") == "lobby_update":
                t1 = time.perf_counter()
                break

        rtt_ms = (t1 - t0) * 1000
        app_latencies.append(rtt_ms)
        await asyncio.sleep(0.05)

    await ws.close()
    return ws_ping_latencies, app_latencies


async def main():
    print("=" * 60)
    print("  GOMOKU SERVER LATENCY TEST")
    print(f"  Server: {SERVER_URL}")
    print(f"  Samples per test: {NUM_PINGS}")
    print("=" * 60)

    # 1. Connection time (multiple samples)
    print("\n[1/4] Measuring TCP+WebSocket connection time...")
    connect_times = []
    for i in range(5):
        ct = await measure_connection_time()
        connect_times.append(ct)
        print(f"  Connect #{i+1}: {ct:.2f} ms")
        await asyncio.sleep(0.1)
    report_stats("TCP + WebSocket Handshake", connect_times)

    # 2. Auth round-trip (multiple samples)
    print("\n[2/4] Measuring authenticate -> authenticated latency...")
    auth_times = []
    for i in range(5):
        at = await measure_auth_latency()
        if at is not None:
            auth_times.append(at)
            print(f"  Auth #{i+1}: {at:.2f} ms")
        await asyncio.sleep(0.2)
    if auth_times:
        report_stats("Authenticate Round-Trip", auth_times)

    # 3. Ping/pong and app-level latencies
    print(f"\n[3/4] Measuring WebSocket ping/pong latency ({NUM_PINGS} samples)...")
    print(f"[4/4] Measuring application-level round-trip ({NUM_PINGS} samples)...")
    ws_pings, app_latencies = await measure_ping_pong_latencies()

    report_stats("WebSocket Ping/Pong (Protocol-Level RTT)", ws_pings)
    report_stats("Application-Level Round-Trip (list_lobby -> lobby_update)", app_latencies)

    # ---- Summary & Recommendations ----
    # Worst-case latency is what matters for time budgeting
    all_latencies = ws_pings + app_latencies
    worst_rtt = max(all_latencies)
    p99_rtt = percentile(all_latencies, 99)
    p95_rtt = percentile(all_latencies, 95)
    mean_rtt = statistics.mean(all_latencies)

    print("\n" + "=" * 60)
    print("  BUDGET ANALYSIS (5.0s server time limit)")
    print("=" * 60)
    print(f"\n  Combined RTT stats (all {len(all_latencies)} measurements):")
    print(f"    Mean:   {mean_rtt:.2f} ms")
    print(f"    P95:    {p95_rtt:.2f} ms")
    print(f"    P99:    {p99_rtt:.2f} ms")
    print(f"    Max:    {worst_rtt:.2f} ms")

    # For move submission, we need: send_move_time + one-way latency
    # One-way ~= RTT/2, but we should budget for full RTT to be safe
    # (clock skew, server processing, etc.)

    # Current budget: 4250ms (750ms buffer)
    for budget_ms, buffer_ms, label in [
        (4000, 1000, "Conservative (1000ms buffer)"),
        (4250,  750, "Current     (750ms buffer)"),
        (4500,  500, "Aggressive  (500ms buffer)"),
        (4750,  250, "Very Aggr.  (250ms buffer)"),
        (4850,  150, "Extreme     (150ms buffer)"),
    ]:
        # Effective margin = buffer - worst-case RTT
        margin_p99 = buffer_ms - p99_rtt
        margin_max = buffer_ms - worst_rtt
        margin_p95 = buffer_ms - p95_rtt

        if margin_max > 50:
            risk = "LOW RISK"
        elif margin_max > 0:
            risk = "MODERATE RISK"
        elif margin_p99 > 0:
            risk = "HIGH RISK (max exceeds buffer)"
        else:
            risk = "CRITICAL RISK (p99 exceeds buffer)"

        print(f"\n  {label}:")
        print(f"    Budget: {budget_ms}ms | Buffer: {buffer_ms}ms")
        print(f"    Margin after P95 RTT:  {margin_p95:.0f}ms")
        print(f"    Margin after P99 RTT:  {margin_p99:.0f}ms")
        print(f"    Margin after Max RTT:  {margin_max:.0f}ms")
        print(f"    Assessment: {risk}")

    print("\n" + "=" * 60)
    print("  RECOMMENDATION")
    print("=" * 60)

    if worst_rtt < 100:
        print(f"\n  Network latency is very low (max RTT: {worst_rtt:.1f}ms).")
        if worst_rtt < 50:
            print("  -> 4750ms budget (250ms buffer) is feasible for competitive play.")
            print("  -> 4500ms budget (500ms buffer) is SAFE and recommended.")
        else:
            print("  -> 4500ms budget (500ms buffer) is feasible but tight.")
            print("  -> 4250ms budget (750ms buffer) is recommended for safety.")
    elif worst_rtt < 250:
        print(f"\n  Network latency is moderate (max RTT: {worst_rtt:.1f}ms).")
        print("  -> 4500ms budget (500ms buffer) is RISKY.")
        print("  -> 4250ms budget (750ms buffer) is recommended.")
    else:
        print(f"\n  Network latency is HIGH (max RTT: {worst_rtt:.1f}ms).")
        print(f"  -> Need at least {int(worst_rtt * 1.5)}ms buffer.")
        print(f"  -> Recommended budget: {5000 - int(worst_rtt * 1.5)}ms.")

    print()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nAborted.")
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()
