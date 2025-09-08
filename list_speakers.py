import sounddevice as sd
for i,d in enumerate(sd.query_devices()):
    if d["max_output_channels"]>0:
        print(f"{i:2d}: {d['name']}")
