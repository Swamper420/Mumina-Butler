import sys

from bot import MadnessBot

if __name__ == "__main__":
    bot = MadnessBot()
    sys.exit(bot.run() or 0)
