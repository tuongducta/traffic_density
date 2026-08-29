from src.gpu_launcher import relaunch_with_gpu

relaunch_with_gpu(__file__)

from src.improve_vehicle_model import main  # noqa: E402

if __name__ == "__main__":
    main()
