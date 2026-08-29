from src.gpu_launcher import relaunch_with_gpu

relaunch_with_gpu(__file__)

from src.hard_negative_mining import main  # noqa: E402

if __name__ == "__main__":
    main()
