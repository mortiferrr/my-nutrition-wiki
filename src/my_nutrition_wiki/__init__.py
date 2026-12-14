import asyncio


def main() -> None:
    from .bot import Settings, run

    asyncio.run(run(Settings.from_env()))
