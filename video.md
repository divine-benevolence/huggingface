---
title: The Film
dek: "A model that can recite but not answer goes to school: with examples, with comparisons, and with nothing but right or wrong. One of the lessons fails, and that is the most useful one."
wide: true
bodyclass: no-terms
ten: |
  A little computer brain works in a parcel depot. It has read thousands of notes, but nobody has ever asked it anything. So first it has to learn that a question wants an answer.

  Then it learns to stop chattering. And at last it gets no help any more: it tries eight times, and somebody only says “right” or “wrong”. That works very well, but only if it gets it right now and then. If you are always wrong, “wrong” teaches you nothing.
try: "Play the last lesson: somebody thinks of a gesture, you try eight times and only hear right or wrong. Then again with a gesture that is far too difficult. What is the difference?"
src: [blender, pocket-tts, tts-voices, ffmpeg]
---
{% include video.html %}

## How it was made

The warehouse, the parcels and the scale were modelled and rendered in Blender. The numbers and curves are from the training runs of chapters 12 to 16, on an ordinary processor. The voice is synthetic: Pocket TTS by Kyutai, an open speech model that runs on an ordinary processor, with the timbre of Alba MacKenna (CC BY 4.0). A speech recognizer has listened to every scene and compared it with the script. The program that puts it all together is in [`tools/film`](https://github.com/divine-benevolence/huggingface/tree/main/tools/film).

## The text

{% include transcript.html %}
