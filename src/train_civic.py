from ultralytics import YOLO

def restart_training():
    # 1. Point to the last saved checkpoint
    # Make sure this path is correct for your 'train4' folder
    model = YOLO(r'C:\Users\Aryan\runs\detect\train4\weights\last.pt')
    
    # 2. Resume the training
    # This will pick up right from Epoch 20
    model.train(resume=True)

if __name__ == '__main__':
    # This 'if' statement is the magic fix for Windows!
    restart_training()