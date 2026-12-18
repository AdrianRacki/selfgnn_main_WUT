# uv run python src/main.py --experiment=idac --holdout data.datamodule.seed=1 run_name=GINcross_meanpool_global_v1 trainer.trainer.max_epochs=50 model=GIN_mean
# uv run python src/main.py --experiment=idac --holdout data.datamodule.seed=2 run_name=GINcross_meanpool_global_v2 trainer.trainer.max_epochs=50 model=GIN_mean
# uv run python src/main.py --experiment=idac --holdout data.datamodule.seed=3 run_name=GINcross_meanpool_global_v3 trainer.trainer.max_epochs=50 model=GIN_mean
# uv run python src/main.py --experiment=idac --holdout data.datamodule.seed=4 run_name=GINcross_meanpool_global_v4 trainer.trainer.max_epochs=50 model=GIN_mean
# uv run python src/main.py --experiment=idac --holdout data.datamodule.seed=5 run_name=GINcross_meanpool_global_v5 trainer.trainer.max_epochs=50 model=GIN_mean
# uv run python src/main.py --experiment=idac --holdout data.datamodule.seed=6 run_name=GINcross_meanpool_global_v6 trainer.trainer.max_epochs=50 model=GIN_mean
# uv run python src/main.py --experiment=idac --holdout data.datamodule.seed=7 run_name=GINcross_meanpool_global_v7 trainer.trainer.max_epochs=50 model=GIN_mean
# uv run python src/main.py --experiment=idac --holdout data.datamodule.seed=8 run_name=GINcross_meanpool_global_v8 trainer.trainer.max_epochs=50 model=GIN_mean
# uv run python src/main.py --experiment=idac --holdout data.datamodule.seed=9 run_name=GINcross_meanpool_global_v9 trainer.trainer.max_epochs=50 model=GIN_mean
# uv run python src/main.py --experiment=idac --holdout data.datamodule.seed=10 run_name=GINcross_meanpool_global_v10 trainer.trainer.max_epochs=50 model=GIN_mean

# uv run python src/main.py --experiment=idac --holdout data.datamodule.seed=1 run_name=GINcross_meanpool_noglobal_v1 trainer.trainer.max_epochs=50 model=GIN_mean model.projector_layer.append_global_features=false
# uv run python src/main.py --experiment=idac --holdout data.datamodule.seed=2 run_name=GINcross_meanpool_noglobal_v2 trainer.trainer.max_epochs=50 model=GIN_mean model.projector_layer.append_global_features=false
# uv run python src/main.py --experiment=idac --holdout data.datamodule.seed=3 run_name=GINcross_meanpool_noglobal_v3 trainer.trainer.max_epochs=50 model=GIN_mean model.projector_layer.append_global_features=false
# uv run python src/main.py --experiment=idac --holdout data.datamodule.seed=4 run_name=GINcross_meanpool_noglobal_v4 trainer.trainer.max_epochs=50 model=GIN_mean model.projector_layer.append_global_features=false
# uv run python src/main.py --experiment=idac --holdout data.datamodule.seed=5 run_name=GINcross_meanpool_noglobal_v5 trainer.trainer.max_epochs=50 model=GIN_mean model.projector_layer.append_global_features=false
# uv run python src/main.py --experiment=idac --holdout data.datamodule.seed=6 run_name=GINcross_meanpool_noglobal_v6 trainer.trainer.max_epochs=50 model=GIN_mean model.projector_layer.append_global_features=false
# uv run python src/main.py --experiment=idac --holdout data.datamodule.seed=7 run_name=GINcross_meanpool_noglobal_v7 trainer.trainer.max_epochs=50 model=GIN_mean model.projector_layer.append_global_features=false
# uv run python src/main.py --experiment=idac --holdout data.datamodule.seed=8 run_name=GINcross_meanpool_noglobal_v8 trainer.trainer.max_epochs=50 model=GIN_mean model.projector_layer.append_global_features=false
# uv run python src/main.py --experiment=idac --holdout data.datamodule.seed=9 run_name=GINcross_meanpool_noglobal_v9 trainer.trainer.max_epochs=50 model=GIN_mean model.projector_layer.append_global_features=false
# uv run python src/main.py --experiment=idac --holdout data.datamodule.seed=10 run_name=GINcross_meanpool_noglobal_v10 trainer.trainer.max_epochs=50 model=GIN_mean model.projector_layer.append_global_features=false

# uv run python src/main.py --experiment=idac --holdout data.datamodule.seed=1 run_name=GINcross_meanpool_noglobalnoatomic_v1 trainer.trainer.max_epochs=50 model=GIN_mean data=idac_simple model.projector_layer.append_global_features=false
# uv run python src/main.py --experiment=idac --holdout data.datamodule.seed=2 run_name=GINcross_meanpool_noglobalnoatomic_v2 trainer.trainer.max_epochs=50 model=GIN_mean data=idac_simple model.projector_layer.append_global_features=false
# uv run python src/main.py --experiment=idac --holdout data.datamodule.seed=3 run_name=GINcross_meanpool_noglobalnoatomic_v3 trainer.trainer.max_epochs=50 model=GIN_mean data=idac_simple model.projector_layer.append_global_features=false
# uv run python src/main.py --experiment=idac --holdout data.datamodule.seed=4 run_name=GINcross_meanpool_noglobalnoatomic_v4 trainer.trainer.max_epochs=50 model=GIN_mean data=idac_simple model.projector_layer.append_global_features=false
# uv run python src/main.py --experiment=idac --holdout data.datamodule.seed=5 run_name=GINcross_meanpool_noglobalnoatomic_v5 trainer.trainer.max_epochs=50 model=GIN_mean data=idac_simple model.projector_layer.append_global_features=false
# uv run python src/main.py --experiment=idac --holdout data.datamodule.seed=6 run_name=GINcross_meanpool_noglobalnoatomic_v6 trainer.trainer.max_epochs=50 model=GIN_mean data=idac_simple model.projector_layer.append_global_features=false
# uv run python src/main.py --experiment=idac --holdout data.datamodule.seed=7 run_name=GINcross_meanpool_noglobalnoatomic_v7 trainer.trainer.max_epochs=50 model=GIN_mean data=idac_simple model.projector_layer.append_global_features=false
# uv run python src/main.py --experiment=idac --holdout data.datamodule.seed=8 run_name=GINcross_meanpool_noglobalnoatomic_v8 trainer.trainer.max_epochs=50 model=GIN_mean data=idac_simple model.projector_layer.append_global_features=false
# uv run python src/main.py --experiment=idac --holdout data.datamodule.seed=9 run_name=GINcross_meanpool_noglobalnoatomic_v9 trainer.trainer.max_epochs=50 model=GIN_mean data=idac_simple model.projector_layer.append_global_features=false
# uv run python src/main.py --experiment=idac --holdout data.datamodule.seed=10 run_name=GINcross_meanpool_noglobalnoatomic_v10 trainer.trainer.max_epochs=50 model=GIN_mean data=idac_simple model.projector_layer.append_global_features=false

# uv run python src/main.py --experiment=idac --ckpt_path="2/948882edeac44df08c8e4910b1c68715/checkpoints/epoch=49-step=18150.ckpt" run_name=GINcross_meanpool_global_v3_predict_fitted model=GIN_mean
uv run python src/main.py --experiment=idac --ckpt_path="2/948882edeac44df08c8e4910b1c68715/checkpoints/epoch=49-step=18150.ckpt" run_name=GINcross_meanpool_global_v3_predict_experimental model=GIN_mean data=idac_raw


uv run python src/main.py --experiment=idac --holdout data.datamodule.seed=3 run_name=GINcross_meanpool_global_v3 trainer.trainer.max_epochs=50 model=GIN_mean
