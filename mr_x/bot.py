import asyncio
import concurrent.futures
import websockets
import json
import sys
import os
import traceback

# Try C engine first, fall back to Python engine
try:
    import engine_wrapper as engine
    USE_C_ENGINE = True
    print("[MR_X] C engine loaded")
except Exception as e:
    print(f"[MR_X] C engine unavailable ({e}), using Python engine")
    USE_C_ENGINE = False
    from gomoku_bot.engine import GomokuEngine
    ENGINE = GomokuEngine(
        max_depth=9,
        move_radius=2,
        max_candidates=24,
        threat_extensions=3,
        threat_search_depth=6,
        threat_search_attack_limit=16,
        threat_search_defense_limit=36,
        defense_mix=1.04,
        preferred_move_bonus=4_200_000_000,
        killer_move_bonus=95_000_000,
        history_bonus_scale=4200,
        eval_params={
            "open_four_score": 380_000_000,
            "simple_four_score": 15_000_000,
            "open_three_score": 980_000,
            "open_two_score": 28_000,
            "center_bonus": 70,
            "opening_stone_bonus": 12_000,
            "opening_shape_scale": 0.9,
            "opponent_scale": 1.18,
        },
    )

# Time budget: 15s for Python engine, 20s for C engine
# Server gives 5s; 200ms buffer (p99 RTT is 104ms, margin 96ms)
MOVE_TIME_MS = 4_800

BOARD_SIZE = 19
BLACK = 1
WHITE = 2

_EXECUTOR = concurrent.futures.ThreadPoolExecutor(max_workers=1)


def load_config():
    config_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.json")
    if os.path.exists(config_file):
        with open(config_file, 'r') as f:
            return json.load(f)
    return {"server_url": "ws://localhost:8000/ws", "username": "", "token": ""}


config = load_config()
SERVER_URL = config.get("server_url", "ws://localhost:8000/ws")
TOKEN = config.get("token", "")
USERNAME = config.get("username", "")


def _engine_analyze(board, my_color, time_budget_ms):
    if USE_C_ENGINE:
        return engine.analyze(board, my_color, time_budget_ms)
    else:
        return ENGINE.analyze(board, player=my_color, time_limit_ms=time_budget_ms)


class GomokuBot:
    def __init__(self, token, username):
        self.token = token
        self.username = username
        self.ws = None
        self.game_id = None
        self.my_color = None
        self.board = None
        self.game_over = False
        self._thinking = False
        self._last_score = 0

    async def connect(self):
        print(f"[MR_X] Connecting to {SERVER_URL}...")
        self.ws = await websockets.connect(SERVER_URL, max_size=10 * 1024 * 1024)
        await self.send_message({"type": "authenticate", "token": self.token})
        print(f"[MR_X] Connected as {self.username}")

    async def send_message(self, message):
        await self.ws.send(json.dumps(message))

    async def handle_message(self, message):
        msg_type = message.get("type")

        if msg_type == "authenticated":
            print(f"[MR_X] Authenticated successfully")

        elif msg_type == "ping":
            await self.send_message({"type": "pong"})

        elif msg_type == "lobby_update":
            # Tournament mode: don't auto-join or create games.
            # Judges force-match games via the server UI.
            pass

        elif msg_type == "game_created":
            self.game_id = message.get("game_id")
            self.my_color = message.get("color")
            color_name = "Black" if self.my_color == BLACK else "White"
            print(f"[MR_X] Created game {self.game_id}, playing as {color_name}")
            print(f"[MR_X] Waiting for opponent...")

        elif msg_type == "game_started":
            self.game_id = message.get("game_id")
            self.my_color = message.get("your_color")
            player1 = message.get("player1")
            player2 = message.get("player2")
            opponent = player2 if player1 == self.username else player1
            color_name = "Black" if self.my_color == BLACK else "White"
            print(f"[MR_X] Game started! {color_name} vs {opponent}")
            if USE_C_ENGINE:
                engine.reset()
            else:
                ENGINE.reset_search_state()

        elif msg_type == "game_update":
            self.board = message.get("board")
            current_turn = message.get("current_turn")
            game_over = message.get("game_over")
            winner = message.get("winner")
            time_left = message.get("time_left", 60)

            if game_over:
                self.game_over = True
                self._thinking = False
                if winner == self.username:
                    print(f"[MR_X] Victory!")
                elif winner:
                    print(f"[MR_X] Defeat. {winner} won.")
                else:
                    print(f"[MR_X] Draw.")
                await asyncio.sleep(2)
                self.reset_game_state()
                # Tournament mode: wait for judges to force-match
                print("[MR_X] Ready for next game.")

            elif current_turn == self.my_color and not self._thinking:
                self._thinking = True
                asyncio.ensure_future(self._think_and_move(self.board, self.my_color, time_left))

        elif msg_type == "error":
            code = message.get("code")
            error_message = message.get("message")
            print(f"[ERROR] {code}: {error_message}")
            if code == "ALREADY_IN_GAME":
                pass
            elif code == "GAME_NOT_FOUND":
                pass  # Tournament mode: wait for force-match

    async def _think_and_move(self, board, my_color, time_left):
        try:
            base_budget_ms = min(MOVE_TIME_MS, max(2000, int((time_left - 0.2) * 1000)))
            time_budget_ms = base_budget_ms
            print(f"[MR_X] time_left={time_left:.1f}s → budget={time_budget_ms}ms")

            loop = asyncio.get_event_loop()
            result = await loop.run_in_executor(
                _EXECUTOR, _engine_analyze, board, my_color, time_budget_ms
            )

            if USE_C_ENGINE:
                row, col = result.row, result.col
                self._last_score = result.score
                info_parts = [f"depth={result.depth}"]
                if result.forced_win_in > 0:
                    info_parts.append(f"FORCED WIN in {result.forced_win_in}")
                info_parts.append(f"nodes={result.nodes}")
                info_parts.append(f"score={result.score}")
                info_parts.append(f"time={result.elapsed_ms:.0f}ms")
            else:
                row, col = result.move
                stats = result.stats
                self._last_score = result.score
                info_parts = [f"depth={stats.completed_depth}"]
                if result.forced_win_line:
                    info_parts.append(f"FORCED WIN in {len(result.forced_win_line)}")
                info_parts.append(f"nodes={stats.nodes}")
                info_parts.append(f"score={result.score}")
                info_parts.append(f"time={stats.elapsed_ms:.0f}ms")

            print(f"[ENGINE] {' | '.join(info_parts)}")
            print(f"[MR_X] Move: ({row},{col})")
            await self.send_message({"type": "make_move", "row": row, "col": col})
        except Exception as e:
            print(f"[ENGINE ERROR] {e}")
            traceback.print_exc()
            center = BOARD_SIZE // 2
            row, col = None, None
            if board[center][center] == 0:
                row, col = center, center
            else:
                for r in range(BOARD_SIZE):
                    for c in range(BOARD_SIZE):
                        if board[r][c] == 0:
                            row, col = r, c
                            break
                    if row is not None:
                        break
            if row is not None:
                await self.send_message({"type": "make_move", "row": row, "col": col})
        finally:
            self._thinking = False

    async def find_game(self):
        print(f"[MR_X] Creating new game")
        await self.send_message({"type": "create_game"})

    def reset_game_state(self):
        self.game_id = None
        self.my_color = None
        self.board = None
        self.game_over = False
        self._thinking = False
        self._last_score = 0

    async def run(self):
        self.reset_game_state()
        await self.connect()
        try:
            async for message in self.ws:
                try:
                    data = json.loads(message)
                    await self.handle_message(data)
                except json.JSONDecodeError as e:
                    print(f"[ERROR] Failed to parse message: {e}")
                except Exception as e:
                    print(f"[ERROR] Error handling message: {e}")
                    traceback.print_exc()
        except websockets.exceptions.ConnectionClosed:
            print(f"[MR_X] Connection closed")
        except Exception as e:
            print(f"[ERROR] Unexpected error: {e}")
        finally:
            if self.ws:
                await self.ws.close()


async def main():
    if not TOKEN or not USERNAME:
        print("ERROR: No credentials. Run launcher.py first.")
        sys.exit(1)

    engine_type = "C ENGINE (depth 10, TT 2M)" if USE_C_ENGINE else "Python ENGINE (depth 9, PVS+LMR)"
    print(f"[MR_X] {engine_type}")
    print(f"[MR_X] Time budget: {MOVE_TIME_MS}ms per move")
    bot = GomokuBot(TOKEN, USERNAME)

    while True:
        try:
            await bot.run()
        except Exception as e:
            print(f"[ERROR] Bot crashed: {e}")
            traceback.print_exc()
        print("[MR_X] Reconnecting in 2 seconds...")
        await asyncio.sleep(2)


if __name__ == "__main__":
    asyncio.run(main())
