# original imagges are in out/<SPECIES>/*
# bird detected images are in out/preds_bird/<SPECIES>/*
# labes are in out/preds_bird/<SPECIES>/labels/*.txt
# for each image (filename) in out/preds_bird/<SPECIES>/* (Do not copy the image in the folder in question, that has been modified, the original image is in out/<SPECIES>/*)
# copy the corresponding image from out/<SPECIES> to out/filtered/<SPECIES> if the corresponding image exists in out/<SPECIES>/*
# copy also the labels from out/preds_bird/<SPECIES>/labels/*.txt to out/filtered/<SPECIES>/labels/*.txt in case the image is copied
# if the image does not exist in out/_preds_bird/<SPECIES>/*, but exists in out/<SPECIES>/*, do not copy it, it is not detected.
#