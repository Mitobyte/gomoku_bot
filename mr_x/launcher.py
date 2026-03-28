import json
import requests
import os
import sys

CONFIG_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.json")


def load_config():
    if os.path.exists(CONFIG_FILE):
        with open(CONFIG_FILE, 'r') as f:
            return json.load(f)
    return {
        "server_url": "ws://localhost:8000/ws",
        "username": "",
        "token": ""
    }


def save_config(config):
    with open(CONFIG_FILE, 'w') as f:
        json.dump(config, f, indent=4)
    print(f"\n  Config saved to {CONFIG_FILE}")


def create_account():
    config = load_config()

    print("\n=== Create MR_X Bot Account ===")

    server_url = input(f"Server URL (default: http://localhost:8000): ").strip()
    if not server_url:
        server_url = "http://localhost:8000"

    username = input("Enter bot username: ").strip()
    if not username:
        print("  Username cannot be empty")
        return

    try:
        print(f"\nConnecting to {server_url}...")
        response = requests.post(f"{server_url}/register", params={"username": username, "is_bot": "true"}, timeout=5)
        data = response.json()

        if "error" in data:
            print(f"\n  Error: {data['error']}")
            return

        ws_url = server_url.replace("http://", "ws://").replace("https://", "wss://") + "/ws"
        config["server_url"] = ws_url
        config["username"] = data["username"]
        config["token"] = data["token"]
        save_config(config)

        print(f"\n  Account created!")
        print(f"  Username: {data['username']}")
        print(f"  Token: {data['token']}")

    except requests.exceptions.ConnectionError:
        print(f"\n  Could not connect to {server_url}. Is the server running?")
    except Exception as e:
        print(f"\n  Error: {e}")


def run_bot():
    config = load_config()

    if not config["username"] or not config["token"]:
        print("\n  No credentials found. Create an account first (option 1).")
        return

    print(f"\n=== Running MR_X ===")
    print(f"Username: {config['username']}")
    print(f"Server: {config['server_url']}")
    print("\nStarting... (Ctrl+C to stop)\n")

    try:
        import bot
        bot.SERVER_URL = config["server_url"]
        bot.TOKEN = config["token"]
        bot.USERNAME = config["username"]

        import asyncio
        asyncio.run(bot.main())
    except KeyboardInterrupt:
        print("\n\n  Bot stopped.")
    except Exception as e:
        print(f"\n  Error running bot: {e}")


def view_config():
    config = load_config()
    print(f"\n  Server: {config['server_url']}")
    print(f"  Username: {config['username'] or '(not set)'}")
    print(f"  Token: {config['token'] or '(not set)'}")


def main_menu():
    while True:
        print("\n" + "=" * 40)
        print("MR_X - Gomoku Terminator")
        print("=" * 40)

        config = load_config()
        if config["username"]:
            print(f"Account: {config['username']}")
        else:
            print("Account: (none)")

        print("\n1) Create account")
        print("2) Run bot")
        print("3) View config")
        print("4) Exit")

        choice = input("\nSelect (1-4): ").strip()

        if choice == "1":
            create_account()
        elif choice == "2":
            run_bot()
        elif choice == "3":
            view_config()
        elif choice == "4":
            print("\nGoodbye!")
            sys.exit(0)
        else:
            print("\n  Invalid option.")


if __name__ == "__main__":
    try:
        main_menu()
    except KeyboardInterrupt:
        print("\n\nGoodbye!")
        sys.exit(0)
