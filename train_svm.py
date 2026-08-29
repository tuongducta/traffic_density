from src.gpu_launcher import relaunch_with_gpu

relaunch_with_gpu(__file__)

from src.train_svm import main  # noqa: E402

if __name__ == "__main__":
    main()
