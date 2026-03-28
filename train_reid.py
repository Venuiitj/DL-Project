import torchreid

datamanager = torchreid.data.ImageDataManager(
    root='dataset',
    sources='market1501',
    targets='market1501',
    height=256,
    width=128,
    batch_size_train=32,
    batch_size_test=100,
    workers=0,
    market1501_500k=False
)

model = torchreid.models.build_model(
    name='osnet_x0_25',
    num_classes=datamanager.num_train_pids,
    pretrained=True
)

optimizer = torchreid.optim.build_optimizer(
    model,
    optim='adam',
    lr=0.0003
)

scheduler = torchreid.optim.build_lr_scheduler(
    optimizer,
    lr_scheduler='single_step',
    stepsize=20
)

engine = torchreid.engine.ImageSoftmaxEngine(
    datamanager,
    model,
    optimizer=optimizer,
    scheduler=scheduler,
    label_smooth=True
)

engine.run(
    save_dir='models',
    max_epoch=10,   # keep small for faster training
    eval_freq=1,
    print_freq=10,
    test_only=False
)