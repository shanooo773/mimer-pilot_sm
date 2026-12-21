# Phase 4 lightweight CNN comparison

Primary CNN seed is 42; additional predefined seeds 43/44 are variability checks, never selected by development performance. No winner is automatically declared. Compare APCER and BPCER jointly with ACER, paired intervals, CPU latency, memory and size.

Data: same 3,200 B2 source paths, 1,616 normal classifier rows; 570 frozen validation sources / 855 trials. No augmentation, external pretraining, new sources, detector or retake policy changes. No official evaluation scoring or verified biometric independence. Prior development-based B2/F1 selection makes this exploratory development analysis.

CNN selection: three component OOF folds, each with a separate component early-stop subset; best epochs selected by inner weighted CE. Fresh refit on each OOF fitting pool generates held-out calibration scores. Final epochs are median fold best epochs; final model is freshly refitted on all normal training rows. The training-only OOF ACER threshold transfers to that model; this transfer can shift score calibration.

Benchmark: CPU for all models, two threads, batch one, identical trial order and warmup procedures. No disk reads, camera or human recapture delays in timing. GPU is used for training only. Classifier core and complete processing are reported separately. CPU high-water RAM includes training, plotting and evaluation; GPU memory records allocator peaks.

Uncertainty: 1,000 paired component resamples, seed42, same resamples across models. Conditional on fitted models, not training-seed or population uncertainty. Separate seed variability is reported without choosing a best seed. ROC/DET curves are descriptive and never calibrate deployment thresholds.

## Measured overall classification results

```csv
configuration,condition,method,n_trials,genuine,spoof,tn_live_correct,fp_live_rejected,fn_spoof_accepted,tp_spoof_rejected,apcer_pct,bpcer_pct,acer_pct,balanced_accuracy_pct,accuracy_pct,retake_rate_pct,live_retry_rate_pct,spoof_retake_rate_pct,latency_mean_ms,latency_median_ms,latency_p95_ms
D0,overall,Baseline (No Retake),855,456,399,381,75,187,212,46.8671679197995,16.447368421052634,31.657268170426068,68.34273182957394,69.35672514619883,0.0,0.0,0.0,6.629792982456141,6.486,8.099599999999995
D0,overall,One Optional Retake,855,456,399,397,59,138,261,34.58646616541353,12.938596491228072,23.7625313283208,76.2374686716792,76.95906432748538,70.87719298245614,65.13157894736842,77.44360902255639,7.433898245614035,7.239,9.523599999999997
D1,overall,Baseline (No Retake),855,456,399,331,125,129,270,32.33082706766917,27.412280701754387,29.871553884711776,70.12844611528823,70.29239766081871,0.0,0.0,0.0,16.727719298245614,16.404,19.7593
D1,overall,One Optional Retake,855,456,399,385,71,70,329,17.543859649122805,15.570175438596491,16.557017543859647,83.44298245614036,83.50877192982456,70.87719298245614,65.13157894736842,77.44360902255639,17.53653216374269,17.144,21.2053
D2_seed42,overall,Baseline (No Retake),855,456,399,8,448,0,399,0.0,98.24561403508773,49.122807017543856,50.877192982456144,47.60233918128655,0.0,0.0,0.0,5.712487719298245,5.452,8.5995
D2_seed42,overall,One Optional Retake,855,456,399,13,443,0,399,0.0,97.14912280701752,48.57456140350877,51.42543859649123,48.187134502923975,70.87719298245614,65.13157894736842,77.44360902255639,6.7213461988304095,6.41,10.2346
D2_seed43,overall,Baseline (No Retake),855,456,399,304,152,230,169,57.64411027568922,33.33333333333333,45.48872180451128,54.51127819548872,55.32163742690059,0.0,0.0,0.0,6.090914619883041,5.89,9.032899999999998
D2_seed43,overall,One Optional Retake,855,456,399,377,79,306,93,76.69172932330827,17.324561403508774,47.00814536340853,52.99185463659148,54.97076023391813,70.87719298245614,65.13157894736842,77.44360902255639,7.324154385964912,7.116,11.0067
D2_seed44,overall,Baseline (No Retake),855,456,399,230,226,73,326,18.29573934837093,49.56140350877193,33.92857142857143,66.07142857142857,65.02923976608187,0.0,0.0,0.0,5.617887719298246,5.298,8.520299999999999
D2_seed44,overall,One Optional Retake,855,456,399,291,165,100,299,25.062656641604008,36.18421052631579,30.6234335839599,69.3765664160401,69.00584795321637,70.87719298245614,65.13157894736842,77.44360902255639,6.508571929824561,6.153,9.9364
```

## Measured resources

```csv
benchmark_batch_size,benchmark_device,benchmark_threads,model_size_bytes,name,reused_historical_training_seconds,reused_model,timing_scope,trainable_parameters,training_components,training_duration_seconds,training_samples,validation_trials,warmup_per_method,worker_elapsed_seconds,peak_cpu_ram_bytes,gpu_peak_allocated_bytes,gpu_peak_reserved_bytes
1,cpu,2,18448,D0,,False,perf_counter; batch one; 20 warmups/method by default; disk/camera/human delay excluded; no GPU inference timing used,,78,10.239096263999954,1616,855,20,28.947355334999884,1099046912,,
1,cpu,2,52432,D1,,False,perf_counter; batch one; 20 warmups/method by default; disk/camera/human delay excluded; no GPU inference timing used,,78,39.87802932600016,1616,855,20,76.1141247779999,1099046912,,
1,cpu,2,92445,D2_seed42,,False,perf_counter; batch one; 20 warmups/method by default; disk/camera/human delay excluded; no GPU inference timing used,15114.0,78,20.435335592999763,1616,855,20,41.37452101300005,1676533760,128674304.0,144703488.0
1,cpu,2,92445,D2_seed43,,False,perf_counter; batch one; 20 warmups/method by default; disk/camera/human delay excluded; no GPU inference timing used,15114.0,78,18.764841002000594,1616,855,20,43.39369706799994,1694588928,128674304.0,144703488.0
1,cpu,2,92445,D2_seed44,,False,perf_counter; batch one; 20 warmups/method by default; disk/camera/human delay excluded; no GPU inference timing used,15114.0,78,16.363168531999463,1616,855,20,39.29155294399993,1693675520,128674304.0,144703488.0
```

## Measured CPU latency

```csv
configuration,condition,method,scope,mean_ms,median_ms,p95_ms,warmup_per_method,batch_size,device,threads
D0,overall,Baseline (No Retake),preparation_ms,4.298359805850276,4.2450800001461175,4.79227000002993,20,1,cpu,2
D0,overall,Baseline (No Retake),inference_ms,1.1070870198884155,1.086160999875574,1.2686351000638751,20,1,cpu,2
D0,overall,Baseline (No Retake),complete_ms,6.6298009567330345,6.486297000037666,8.099553900069619,20,1,cpu,2
D0,overall,One Optional Retake,preparation_ms,4.325754635092167,4.270779000080438,4.859320200012006,20,1,cpu,2
D0,overall,One Optional Retake,inference_ms,1.0911851497062155,1.0830569999598083,1.2157273998809617,20,1,cpu,2
D0,overall,One Optional Retake,complete_ms,7.433891819880434,7.238721000021542,9.523381000076368,20,1,cpu,2
D1,overall,Baseline (No Retake),preparation_ms,14.35402450175516,14.160326000137502,16.45937590001267,20,1,cpu,2
D1,overall,Baseline (No Retake),inference_ms,1.1103701099427408,1.0883720001402253,1.277885799981959,20,1,cpu,2
D1,overall,Baseline (No Retake),complete_ms,16.727721659651372,16.404414000135148,19.75949930003935,20,1,cpu,2
D1,overall,One Optional Retake,preparation_ms,14.352129736841048,14.079304999995657,16.432321299998875,20,1,cpu,2
D1,overall,One Optional Retake,inference_ms,1.1032375976627231,1.0885070000767882,1.2527857999657497,20,1,cpu,2
D1,overall,One Optional Retake,complete_ms,17.536537733338807,17.14446500000122,21.20564910001121,20,1,cpu,2
D2_seed42,overall,Baseline (No Retake),preparation_ms,1.840958649125092,1.639560000057827,3.556076599966218,20,1,cpu,2
D2_seed42,overall,Baseline (No Retake),inference_ms,2.482328671342588,2.4429249999684544,2.88150649992076,20,1,cpu,2
D2_seed42,overall,Baseline (No Retake),complete_ms,5.712491888887502,5.452356999967378,8.599221800068335,20,1,cpu,2
D2_seed42,overall,One Optional Retake,preparation_ms,1.8604784327526536,1.6415360000792134,3.6041944000317017,20,1,cpu,2
D2_seed42,overall,One Optional Retake,inference_ms,2.477410819881442,2.4336869998933253,2.858823099950314,20,1,cpu,2
D2_seed42,overall,One Optional Retake,complete_ms,6.721358811698832,6.409742999949231,10.234974099967074,20,1,cpu,2
D2_seed43,overall,Baseline (No Retake),preparation_ms,1.7966866210569037,1.6113040001073389,3.4730127000102584,20,1,cpu,2
D2_seed43,overall,Baseline (No Retake),inference_ms,2.5343879859676703,2.4966290000065783,2.855075100069371,20,1,cpu,2
D2_seed43,overall,Baseline (No Retake),complete_ms,6.090905190639636,5.889554999839675,9.032691499874089,20,1,cpu,2
D2_seed43,overall,One Optional Retake,preparation_ms,1.8073737883034415,1.5935189999254362,3.536520699935864,20,1,cpu,2
D2_seed43,overall,One Optional Retake,inference_ms,2.519952178946044,2.49613099981616,2.8004849000581085,20,1,cpu,2
D2_seed43,overall,One Optional Retake,complete_ms,7.324135656138461,7.115799999837691,11.006764599937924,20,1,cpu,2
D2_seed44,overall,Baseline (No Retake),preparation_ms,1.8417344526316373,1.6683469998497458,3.55233899997529,20,1,cpu,2
D2_seed44,overall,Baseline (No Retake),inference_ms,2.525686588305104,2.484271999946941,2.8854907999402712,20,1,cpu,2
D2_seed44,overall,Baseline (No Retake),complete_ms,5.617888328656564,5.298185999890848,8.52032679995318,20,1,cpu,2
D2_seed44,overall,One Optional Retake,preparation_ms,1.8596768947329152,1.6394879999097611,3.4836758999745143,20,1,cpu,2
D2_seed44,overall,One Optional Retake,inference_ms,2.504941571926032,2.4616519999653974,2.834936599924731,20,1,cpu,2
D2_seed44,overall,One Optional Retake,complete_ms,6.50855126666942,6.153132999997979,9.936576299946864,20,1,cpu,2
```

See per-model confusion/ROC/DET curves, training histories, calibration records, paired prediction CSV and bootstrap intervals. Supplied F1 values are not treated as saved evidence. Mirror license remains Unknown, informational only.
