shot=1
train_dataset=visa
val_dataset=mvtec


python test.py \
--normal_json_path ./datasets/train_${train_dataset}_normal \
--outlier_json_path ./datasets/train_${train_dataset}_outlier \
--val_normal_json_path ./datasets/val_${val_dataset}_normal \
--val_outlier_json_path ./datasets/val_${val_dataset}_outlier \
--shot ${shot} > logs/test_${train_dataset}_to_${val_dataset}_${shot}.txt 2>&1 &



#python main.py \
#--normal_json_path ./datasets/train_${train_dataset}_normal \
#--outlier_json_path ./datasets/train_${train_dataset}_outlier \
#--val_normal_json_path ./datasets/val_${val_dataset}_normal \
#--val_outlier_json_path ./datasets/val_${val_dataset}_outlier \
#--shot ${shot} > logs/train_${train_dataset}_to_${val_dataset}_${shot}.txt 2>&1 &