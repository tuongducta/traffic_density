from src.gpu_launcher import relaunch_with_gpu

relaunch_with_gpu(__file__)

from src.train_density import main  # noqa: E402

if __name__ == "__main__":
    main()
