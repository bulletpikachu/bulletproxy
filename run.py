import uvicorn

from app.config import load_config


def main() -> None:
    cfg = load_config()
    uvicorn.run(
        "app.main:get_app",
        factory=True,
        host=cfg.server.host,
        port=cfg.server.port,
        log_level="info",
    )


if __name__ == "__main__":
    main()
