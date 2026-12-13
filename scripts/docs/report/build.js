const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, HeadingLevel, AlignmentType, Table, TableRow, TableCell,
  WidthType, ShadingType, BorderStyle, ImageRun, PageBreak, Footer, PageNumber, LevelFormat,
  TableOfContents,
} = require("docx");

const ROOT = require("path").resolve(__dirname, "../../..") + "/";
const FIG = ROOT + "reports/figures/";
const RFIG = ROOT + "reports/final/report/figures/";
const OUT = process.argv[2] || ROOT + "reports/final/report/AI_Workout_Coach_Report.docx";

const FONT = "Cambria";
const INK = "1F1F1F";
const children = [];
let figN = 0, tabN = 0;

// "**bold**" and "*italic*" inline markup
function runs(s, base = {}) {
  const out = [];
  const re = /(\*\*[^*]+\*\*|\*[^*]+\*)/g;
  let last = 0, m;
  while ((m = re.exec(s))) {
    if (m.index > last) out.push(new TextRun({ text: s.slice(last, m.index), ...base }));
    const t = m[0];
    if (t.startsWith("**")) out.push(new TextRun({ text: t.slice(2, -2), bold: true, ...base }));
    else out.push(new TextRun({ text: t.slice(1, -1), italics: true, ...base }));
    last = m.index + t.length;
  }
  if (last < s.length) out.push(new TextRun({ text: s.slice(last), ...base }));
  return out;
}
const P = (s, o = {}) => children.push(new Paragraph({ children: runs(s), alignment: AlignmentType.JUSTIFIED, spacing: { after: 140, line: 300 }, ...o }));
const H1 = (s) => children.push(new Paragraph({ text: s, heading: HeadingLevel.HEADING_1 }));
const H2 = (s) => children.push(new Paragraph({ text: s, heading: HeadingLevel.HEADING_2 }));
const H3 = (s) => children.push(new Paragraph({ text: s, heading: HeadingLevel.HEADING_3 }));
const B = (s, lvl = 0) => children.push(new Paragraph({ children: runs(s), numbering: { reference: "bul", level: lvl }, alignment: AlignmentType.JUSTIFIED, spacing: { after: 80, line: 290 } }));
let numInst = 1;
const newList = () => { numInst++; };
const N = (s) => children.push(new Paragraph({ children: runs(s), numbering: { reference: "num", level: 0, instance: numInst }, alignment: AlignmentType.JUSTIFIED, spacing: { after: 80, line: 290 } }));
const brk = () => children.push(new Paragraph({ children: [new PageBreak()] }));

function fig(file, widthCm, caption) {
  const buf = fs.readFileSync(file);
  // read PNG size
  const w = buf.readUInt32BE(16), h = buf.readUInt32BE(20);
  const px = Math.round(widthCm * 37.8);
  figN++;
  children.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 120, after: 60 }, keepNext: true,
    children: [new ImageRun({ type: "png", data: buf, transformation: { width: px, height: Math.round(px * h / w) } })] }));
  children.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 220 },
    children: [new TextRun({ text: `Figure ${figN}. `, bold: true, size: 19 }), ...runs(caption, { size: 19, italics: false })] }));
}

const border = { style: BorderStyle.SINGLE, size: 4, color: "999999" };
const none = { style: BorderStyle.NONE, size: 0, color: "FFFFFF" };
function table(caption, headers, rows, widths, align) {
  tabN++;
  const total = widths.reduce((a, b) => a + b, 0);
  children.push(new Paragraph({ keepNext: true, spacing: { before: 120, after: 80 },
    children: [new TextRun({ text: `Table ${tabN}. `, bold: true, size: 19 }), ...runs(caption, { size: 19 })] }));
  const cell = (t, i, head, shade) => new TableCell({
    width: { size: widths[i], type: WidthType.DXA },
    margins: { top: 60, bottom: 60, left: 100, right: 100 },
    borders: { top: head ? border : none, bottom: border, left: none, right: none },
    shading: shade ? { type: ShadingType.CLEAR, color: "auto", fill: "F2F2F2" } : undefined,
    children: [new Paragraph({ keepNext: true, alignment: (align && align[i] === "r") ? AlignmentType.RIGHT : AlignmentType.LEFT,
      children: runs(String(t), { size: 19, bold: head ? true : undefined }) })],
  });
  children.push(new Table({
    width: { size: total, type: WidthType.DXA }, columnWidths: widths,
    rows: [new TableRow({ tableHeader: true, children: headers.map((h, i) => cell(h, i, true, true)) }),
      ...rows.map((r) => new TableRow({ cantSplit: true, children: r.map((c, i) => cell(c, i, false, false)) }))],
  }));
  children.push(new Paragraph({ spacing: { after: 120 }, children: [] }));
}

// ------------------------------------------------------------------ cover
children.push(new Paragraph({ spacing: { before: 2400 }, alignment: AlignmentType.CENTER,
  children: [new TextRun({ text: "Deep Learning & Big Data · 2026–2027", size: 24, color: "555555" })] }));
children.push(new Paragraph({ spacing: { before: 600, after: 200 }, alignment: AlignmentType.CENTER,
  children: [new TextRun({ text: "AI Workout Coach", size: 64, bold: true })] }));
children.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 1400 },
  children: [new TextRun({ text: "Recognising exercises, counting reps, checking form and deciding when to stop, from a phone camera and a smartwatch", size: 26, italics: true, color: "333333" })] }));
children.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 100 },
  children: [new TextRun({ text: "Final project report", size: 24 })] }));
children.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 100 },
  children: [new TextRun({ text: "Yassine Nemri  ·  Iheb Lamouchi", size: 26, bold: true })] }));
children.push(new Paragraph({ alignment: AlignmentType.CENTER,
  children: [new TextRun({ text: "December 2026", size: 24, color: "555555" })] }));
brk();

// ------------------------------------------------------------------ abstract + toc
children.push(new Paragraph({ text: "Abstract", heading: HeadingLevel.HEADING_1 }));
P("Fitness apps are good at recording what you did: which exercise, how many reps, your heart rate. Very few of them tell you when to stop, which is the moment where injuries usually happen. In this project we built a coach that watches a set through a phone camera, reads heart rate from a Galaxy Watch 7, and gives one of three answers after every rep: keep going, slow down, or stop. The system is made of three models that we trained ourselves: Model 1 recognises the exercise and counts reps, Model 2 checks the form of each rep, and Model 3 estimates fatigue from the speed of each rep compared with the person's own baseline. The data side uses Spark to build a per-rep history of 1.46 million synchronised sensor rows and Kafka to stream pose and heart rate in real time.");
P("Model 1 reaches a macro-F1 of **0.884** on people it never saw and counts reps with a mean error of **0.49** per set. Model 2 detects form mistakes above chance on unseen people (56 % on squats with 5 classes, 0.73 balanced accuracy on gym squats). For Model 3, we found that the public data we planned to use (MM-Fit) does not contain real fatigue, so a learned fatigue model was not possible on it. We report this as a negative result. We then validated our velocity-loss stop rule on an external dataset with labelled fatigue: it stopped 4 of 5 fatigued sets and 0 of 8 fresh sets. Some goals were not reached, mainly because a knee injury of one of us prevented the multi-week recordings we had planned. We explain each result, each failure, and what we would do next.");

children.push(new Paragraph({ pageBreakBefore: true, spacing: { before: 360, after: 160 }, children: [new TextRun({ text: "Contents", bold: true, size: 32 })] }));
children.push(new TableOfContents("Contents", { hyperlink: true, headingStyleRange: "1-2" }));
children.push(new Paragraph({ children: [new TextRun({ text: "(If the table of contents is empty, right-click it in Word and choose Update Field.)", size: 18, italics: true, color: "777777" })] }));
brk();

// ------------------------------------------------------------------ 1 intro
H1("1. Introduction");
H2("1.1 Why this project");
P("Both of us train in a gym, and we noticed the same thing: the apps on our phones and watches count reps and log heart rate, but none of them tells you that the last two reps were much slower than the first ones, or that your knees started to move inward. A human coach sees this immediately. Most strength-training injuries come from the last reps of a set, when technique breaks down because the muscles are tired. So the question we wanted to answer was simple: **can a phone and a watch tell you when to stop?**");
P("In strength-training research this idea already exists under the name *velocity loss*: when the speed of a rep drops by around 20 to 30 % compared with the first reps, the athlete is close to failure. Coaches measure it with a sensor attached to the barbell. We wanted to measure the same thing from the camera skeleton instead, so that anyone with a phone can use it, and to compare each person with their own history instead of a general threshold.");

H2("1.2 Research questions");
P("We fixed four research questions at the start of the project and kept them until the end, even when the answers were not the ones we hoped for:");
B("**RQ1 · Generalisation.** Does a model trained on public data recognise exercises and count reps on people it has never seen?");
B("**RQ2 · Heart rate.** Does the heart rate from the watch detect fatigue better than movement alone?");
B("**RQ3 · Personal baseline.** Does comparing a person with their own history warn earlier than a general model? This is our main idea.");
B("**RQ4 · Real life.** Do the models still work on our own phone and watch, in a real gym?");
P("We also set numeric targets before running the final experiments (macro-F1 ≥ 0.85 for recognition, rep error ≤ 0.5, and so on). They appear in the scorecard in Section 9, next to what we actually obtained.");

H2("1.3 What we built, in one paragraph");
P("The system has three layers. **Capture:** an iPhone films the set and streams the video over Wi-Fi to a laptop, while the Galaxy Watch 7 sends heart rate over Bluetooth. We built our own small web application for this, the *gym station*. **Processing:** MediaPipe turns each video frame into a skeleton of 18 joints; Kafka carries the pose and heart-rate streams; Spark builds the history of every rep. **Decision:** three models read the skeleton and the history, and a coach policy turns their outputs into a message. Figure 1 shows the full chain.");
fig(RFIG + "pipeline.png", 15.5, "Overview of the system. Only the pose estimator (MediaPipe) is pre-trained; the three models are trained by us.");

// ------------------------------------------------------------------ 2 data
H1("2. Data");
P("A central decision of the project was to **train only on public data and test on data the models never saw**: new people, and later our own recordings. This is the only honest way to answer RQ1 and RQ4. Table 1 lists every dataset and what it was used for.");
table("Datasets used in the project.", ["Dataset", "Content", "Used for"], [
  ["MM-Fit (Strömbäck et al., 2020)", "10 people, 21 sessions, 10 exercises; 3D pose, wrist IMU, heart rate, RGB video; 70.8 M sensor rows", "Model 1, rep counting, Model 3 (training and test)"],
  ["EC3D (Zhao et al., 2022)", "371 lab reps of squats, lunges and planks with labelled mistakes, 4 people", "Model 2 (lab)"],
  ["Mendeley gym form dataset", "26 people, 7 exercises, good vs bad reps filmed in a gym", "Model 2 (gym)"],
  ["Our recordings", "iPhone + Galaxy Watch 7 in our gym: 2 people, 22 sets, 9 exercises", "Real-life test only (never trained on)"],
  ["Public clips + RepCount-A", "Correct vs wrong form clips; 135 counting videos", "Test only"],
  ["PushUpBench", "Long sets (up to 50 reps, 108 s) of push-ups, squats, curls, lunges", "Test only (counting, false alarms)"],
  ["Elshafei et al. (Zenodo 3698242)", "Biceps curls with wrist IMU, sets labelled fresh or fatigued", "Test only (fatigue)"],
], [2600, 4300, 2600]);
P("We split MM-Fit by **person, not by session**: the test set (`test_unseen`) contains only people who are absent from training. A random split would have put the same person in both sets and given numbers that look better than reality. The same logic is used everywhere: leave-one-person-out for EC3D and Mendeley, and our own recordings are never used for training.");
P("**A word on data quality.** We checked every external dataset before trusting it. In MM-Fit, three sessions have no heart rate (w05, w10, w18). In the Elshafei fatigue dataset, the file advertises 10 participants, but when we compared the sheets we found that six of them are exact or rescaled copies of the other four. We therefore used only the four real people. These checks cost time, but without them some of our results would have been inflated.");

// ------------------------------------------------------------------ 3 architecture
H1("3. System and Big Data pipeline");
H2("3.1 The gym station");
P("For RQ4 we needed recordings where video, heart rate and labels (exercise, reps, perceived effort) share the same clock. No free app does this, so we wrote one. The laptop runs a small HTTPS server protected by a PIN; the phone scans a QR code and streams its camera through the browser. The watch is connected over Bluetooth, and we measured the clock offset between the devices (round trip 3.5 ms). After each set the person enters the number of reps and an effort score (RPE, 1 to 10). A single command, `after_session.py`, then runs the whole analysis on a recorded session: pose, Model 1, rep counting, Model 2, heart rate, a quality check, and a report.");
H2("3.2 Spark: from raw sensors to a rep history");
P("MM-Fit stores each sensor at its own sampling rate. We used Spark to synchronise pose, IMU and heart rate on a common timeline (1,460,366 rows for the sessions we use) and to build a **rep table**: one row per rep with its speed, range of motion, duration, heart rate, and the person's baseline. The baselines are computed with Spark window functions that only look at *past* reps, so the models never see the future. The table has 5,918 MM-Fit reps and 269 reps from our own sessions. Figure 2 shows how the synchronisation job scales with the number of cores on our laptop.");
fig(FIG + "spark_runtime.png", 9, "Spark synchronisation of MM-Fit: 57.7 s on 1 core, 40.9 s on 2 cores, 37.1 s on 4 cores. The gain flattens because the job becomes limited by disk reads.");
H2("3.3 Kafka: the live path");
P("For live use, the pose producer publishes one message per frame on the topic `pose.keypoints` and the watch producer publishes heart rate on `watch.hr`. The coach consumes both and publishes its decisions on `coach.events`. Replaying a full MM-Fit session, we measured about 30 pose messages per second, a median model time of 1.3 ms per rep, and a median end-to-end delay of **75 ms** from camera frame to coach message. This is well below what a person can notice during a set.");

// ------------------------------------------------------------------ 4 model 1
H1("4. Model 1: which exercise, and how many reps");
H2("4.1 Method");
P("The input is a window of skeleton frames (and, in some variants, the wrist IMU). Each skeleton is centred on the hips and scaled by the torso length, so that the model does not depend on the person's size or position in the image. We compared three architectures that are natural for time series: a 1D CNN, an LSTM, and a small Transformer encoder, each with three input types (pose only, IMU only, both). All nine combinations were trained with the same budget and evaluated on the unseen people of MM-Fit.");
table("Model 1 benchmark on MM-Fit people never seen in training.", ["Architecture", "Input", "Macro-F1 unseen", "Accuracy unseen", "Train time"], [
  ["CNN", "pose", "0.785", "0.899", "0.4 min"], ["CNN", "IMU", "0.842", "0.936", "0.7 min"], ["CNN", "both", "0.848", "0.938", "1.8 min"],
  ["LSTM", "pose", "0.757", "0.905", "4.2 min"], ["LSTM", "IMU", "0.746", "0.909", "6.7 min"], ["LSTM", "both", "0.821", "0.900", "4.2 min"],
  ["Transformer", "pose", "0.836", "0.894", "8.5 min"], ["Transformer", "IMU", "0.746", "0.889", "8.3 min"], ["**Transformer**", "**both**", "**0.880**", "**0.950**", "24.7 min"],
], [2000, 1300, 2000, 2000, 1700], ["l", "l", "r", "r", "r"]);
P("The Transformer with both inputs was the best. However, in the gym the watch IMU is not always synchronised with the video, so for the live system we kept the **pose-only Transformer** and improved it with **camera augmentation**: during training we randomly rotate the skeleton, mirror it, change its scale and add noise, to imitate a phone placed at a different angle. This raised the pose-only macro-F1 from 0.836 to **0.884**, which is even above the pose+IMU model and above our target of 0.85.");
fig(FIG + "m1_confusion_test_unseen.png", 10.5, "Confusion matrix of Model 1 on unseen MM-Fit people. Most errors are between exercises that move the arms in a similar way.");
H2("4.2 Counting reps");
P("Reps are counted without a neural network. For each exercise we chose the joint signal that moves the most (for example the wrist height for curls, the hip height for squats), smoothed it, and counted peaks with a minimum distance and prominence. On 616 MM-Fit sets the mean absolute error is **0.49 reps per set**, just under our target. On the long PushUpBench sets the error is 0.92 per set, and 11 of 12 sets are within one rep; on the longest set the counter found 49 reps out of 50.");
fig(FIG + "rep_counting_mae.png", 14, "Rep counting error per exercise on MM-Fit.");
H2("4.3 On our own phone (RQ4)");
P("On our own recordings the picture is different. The model labels **14 of 20 sets correctly (0.70, 95 % CI [0.48, 0.85])** and the macro-F1 is 0.50, below our targets of 0.80 and 0.65. We looked at every error to understand why:");
B("**Different camera.** MM-Fit was filmed from one fixed position. Our phone was placed wherever there was space in the gym, at other angles and distances. Augmentation helps but does not cover everything.");
B("**Arm-only exercises.** Lateral raises are recognised as jumping jacks, and triceps extensions as rows. From the arms alone, these movements are really similar; the legs make the difference, and in some of our videos the legs are partly out of frame.");
B("**Small test set.** Twenty sets from two people give a wide confidence interval. One or two sets more or less change the accuracy by 5 to 10 points.");
fig(FIG + "m1_confusion_own.png", 10.5, "Model 1 on our own gym recordings (zero-shot, no own data in training).");
P("A first test of adaptation, training on one of us and testing on the other, already gave 0.75 to 0.92. We did not include it in the headline because it needs more recordings to be reliable, but it shows the direction.");

// ------------------------------------------------------------------ 5 model 2
H1("5. Model 2: is this rep correct?");
H2("5.1 Method");
P("Model 2 looks at one rep at a time and predicts whether the form is correct, or which mistake was made. On EC3D we compared three models with leave-one-person-out validation: an **ST-GCN** (a graph neural network that uses the skeleton as a graph), an **LSTM**, and a **random forest** on six hand-made 2D features (knee angle, hip angle, knee distance, and so on). All three see the skeleton projected at the same camera angle, so the comparison is fair.");
table("Model 2 accuracy on EC3D, leave one person out (mean ± std over 4 people, 45° camera).", ["Model", "Squat (5 classes)", "Lunge (3 classes)", "Plank (4 classes)", "Train time"], [
  ["ST-GCN", "55.6 ± 12.4 %", "68.5 ± 8.2 %", "70.2 ± 19.1 %", "73 min"],
  ["LSTM", "33.3 ± 11.5 %", "61.3 ± 15.7 %", "64.0 ± 18.7 %", "15 min"],
  ["Random forest", "53.8 ± 6.1 %", "71.6 ± 19.3 %", "82.8 ± 7.3 %", "0.2 min"],
  ["Chance level", "20 %", "33 %", "25 %", "–"],
], [2000, 1900, 1900, 1900, 1300], ["l", "r", "r", "r", "r"]);
P("The ST-GCN is slightly better on squats, but the difference (55.6 vs 53.8 %) is smaller than the variation between people, so we do **not** claim that it wins. The random forest is better on lunges and planks and trains in seconds. With only four people, one person can move the mean by ten points; this is why we always report the standard deviation. We also tested the camera angle and found that squat mistakes are easiest to see at about 45° in front of the person, which is where we put the phone in the gym.");
fig(FIG + "m2_accuracy_per_exercise.png", 11, "Model 2 accuracy per exercise on unseen people.");
H2("5.2 In a real gym");
P("EC3D is recorded in a lab. To get closer to our use case we trained a second version on the Mendeley gym dataset (26 people, 7 exercises, good vs bad). The skeleton is cut into windows of 3 seconds. With people never seen in training (5-fold cross-validation grouped by person), a random forest, gradient boosting and a temporal CNN all reach a balanced accuracy of about 0.68 over the 7 exercises, and a squat-only random forest reaches **0.73** (chance is 0.50). A control model that only sees body proportions stays at 0.54, which shows the models really use the movement and not who the person is. In the final system we average the three models, and the output is a probability that the form is correct.");
P("All the sets we recorded ourselves were done with correct form, so they measure false alarms. The plain model called 63 % of our windows correct, which means it still raises too many warnings on a new person and a new camera. Comparing each set with the person's own first set (personal calibration) helps on public data (0.695 instead of 0.678), but on our sets it made the model too strict, so we do not use it yet.");
P("We then tested it on public clips of the same person doing an exercise correctly and incorrectly. For biceps curls, the correct set scores P(correct) = 0.53 and the swinging set 0.11. Over three such pairs, the wrong form scores lower in two. A sceptical reader could say that wrong reps are simply faster; to check this we re-timed both clips to the same tempo, and the result stayed the same (two of three), so the model is not only reacting to speed.");

// ------------------------------------------------------------------ 6 model 3
H1("6. Model 3: when should you stop?");
P("Model 3 is the heart of the project and also the part where we learned the most, mostly from our mistakes. We describe it in the order things actually happened.");
H2("6.1 First version and why it was wrong");
P("Our first idea was to train a model (logistic regression, boosting, GRU, TCN) to predict a *breakdown* label: the rep where speed has dropped enough. We compared five variants: B1 a simple speed rule like commercial apps, B2 a general model with heart rate, B3 a personal model without heart rate, B4 personal with heart rate, B5 general without heart rate. The first results looked like a success: the learned models seemed to beat the apps.");
P("When we looked closer, we found three problems in our own setup:");
N("**The label was circular.** The breakdown label was defined from speed, and speed was also an input. The rule B1 was basically the label itself.");
N("**The metric leaked information.** We used one AUC over all reps of all exercises. A control model that only knew the exercise and the rep number reached 0.773, better than every learned model. It was in fact using the set length, which is information from the future. With a correct, causal evaluation it fell to **0.383**.");
N("**The early claim did not survive.** Once B1 was evaluated fairly (continuous score instead of a 0/1 step), it scored 0.751 against 0.641 for our best personal model. We withdrew the claim that we beat the apps.");
P("We then **froze a new protocol before testing again**: the target is to warn in the two reps before the breakdown, reps after it are excluded, the score is averaged within each exercise, and thresholds are chosen on validation data only. Writing the protocol down before running it was the most important methodological lesson of the project.");
H2("6.2 A cleaner speed signal");
P("We also found that the per-rep speed itself was noisy: for curls, the first rep was more than 20 % off in 54 % of sets, because the direction of movement was estimated again for every rep. We rewrote the measurement (*velocity v2*): one fixed joint signal per exercise, smoothing once per set with a Savitzky–Golay filter, speed measured only in the lifting (concentric) phase, and first or partial reps flagged. This reduced the variation of curl speed from 0.143 to 0.096.");
H2("6.3 MM-Fit does not contain fatigue: a NO-GO");
P("With the clean signal we asked a basic question we should have asked at the start: **do people in MM-Fit get tired at all?** The answer is no. The median speed loss at the end of a set is about zero. Across sets of the same session, later sets are 4 to 8 % slower for some exercises, but every 95 % confidence interval contains 1.0 (no change) and no test is significant (lowest p = 0.15). The participants stopped their sets long before fatigue. Only two exercises had any usable signal.");
P("You cannot learn fatigue from sets that never reach it. Following the decision rule we had written in advance, we declared a **NO-GO** for a learned fatigue model on MM-Fit and kept the simple, explainable rule as the coach's decision: *slow down* when the risk (speed loss compared with the person's first reps) passes 0.20, *stop* when it happens on two reps in a row. Heart rate is shown to the user but not used in the decision, because we could not prove that it helps (RQ2).");
H2("6.4 Testing the rule on real fatigue");
P("A rule that is never tested on real fatigue is only a guess, so we looked for data that does reach fatigue. The Elshafei dataset contains biceps curls with a wrist sensor, where each set is labelled fresh or fatigued. We applied our method without any training on it: cut reps from the arm angle, measure the speed of each rep, compare each set with the person's first set.");
fig(RFIG + "elshafei_sets.png", 14, "Median rep speed of each set relative to the person's first set (Elshafei dataset, 4 real people). The dashed line is our stop zone.");
P("Fatigued sets are clearly slower: **0.77 times** the first set on average, against **1.04** for fresh sets, and a rep takes 3.01 s instead of 1.76 s. The rule stopped **4 of the 5 fatigued sets and 0 of the 8 fresh sets**. The missed one is person P3, whose fatigued set was actually faster; looking at the data, this person probably changed technique (swinging), which our Model 2 is meant to catch. We also checked RQ3 here: a classifier using features *relative to the person's baseline* reached an AUC of 0.894 [0.826, 0.950], against 0.840 [0.772, 0.904] for the same features without the baseline. This supports our main idea, but with only four people the intervals overlap, so we call it a trend, not a proof.");
P("Finally, a coach that stops people for no reason is useless. On the 12 long PushUpBench sets (up to 108 seconds, no fatigue label but no visible slowdown), the coach gave **0 stops** and two *slow downs* (rep 6 of a knee push-up set and rep 18 of a curl set, both reps more than 20 % slower). Two of the PushUpBench sources are 3D-animated avatars rather than real people, which is fine for counting but worth knowing. On six new public clips, it also gave 0 false stops.");
H2("6.5 On our own recording");
P("Figure 8 shows the speed loss per rep on one of our sets (Iheb, push-ups, 14 reps). The speed is flat for the first twelve reps; the last rep is 43 % slower, and the coach says *slow down* at rep 14. This is exactly the behaviour we want. During this set the Bluetooth link of the watch dropped, so there is no heart rate for it, which is one of the practical problems we describe in Section 8.");
fig(FIG + "m3_own/pushups_partner_2026-11-10_PUSHUP_set01.png", 13, "Speed loss per rep on our own push-up set. The coach triggers on the last rep.");

// ------------------------------------------------------------------ 7 engineering
H1("7. Engineering and reproducibility");
P("We wanted every number in this report to be traceable. Each experiment writes a folder under `experiments/` with its configuration, its metrics and the git commit it was run from. The project is a Python package (`awc`) with **137 automated tests** that pass, covering the data loaders, the rep counter, the velocity signal, the coach policy and the Kafka messages. When a number in an earlier report turned out to be wrong, we kept the correction visible instead of silently replacing it (for example, an analysis time of 0.84 s per set that was read from a cache; the real value with pose extraction is 7.8 s).");

// ------------------------------------------------------------------ 8 problems
H1("8. Problems we faced");
newList();
P("Not everything went to plan. These are the main difficulties, roughly in order of impact, and what we did about each of them.");
N("**Iheb's knee injury.** During the project Iheb injured his knee, which blocked us from recording our own training sessions. We had planned three to six weeks of sets taken to failure with effort ratings; we could record only one day (22 sets). We re-planned around public data and baselines computed inside a session.");
N("**Public data never reaches fatigue.** MM-Fit was chosen because it has video, IMU and heart rate together, but its sets end too early. We discovered this late, after building learned models on it (Section 6.3).");
N("**Camera domain shift.** Our phone sees the person from other angles than MM-Fit. Accuracy dropped from 0.88 to 0.70 on our sets; augmentation reduced the gap on public data but did not close it.");
N("**Weak labels on our own sets.** Every set was rated RPE 10 and the number of reps was often left at the default value of 10, so we cannot use our own sets to measure rep-counting accuracy or the effect of effort.");
N("**Watch Bluetooth drops.** The heart-rate link dropped roughly every 30 seconds. We added faster reconnection and a fallback, but some sets have no heart rate.");
N("**Windows tooling.** Kafka's native Windows scripts did not run, so we moved Kafka to Docker. Spark needed the Hadoop `winutils` binaries and its temporary files outside the OneDrive folder, which kept locking them.");
N("**Our own wrong numbers.** A leaky control model and a cached latency made some early results look better than they were. Both were found by re-checking our work and are corrected in this report.");
N("**External data quality.** The fatigue dataset contained duplicated participants (Section 2). We used only the four real ones.");

// ------------------------------------------------------------------ 9 scorecard
H1("9. Results against our goals");
table("Scorecard: targets fixed in advance and what we obtained.", ["Goal", "Target", "Result", "Status"], [
  ["RQ1 · recognise exercises on new people", "macro-F1 ≥ 0.85", "0.884", "Reached"],
  ["Count reps", "MAE ≤ 0.50", "0.49 (MM-Fit), 0.92 long sets", "Reached"],
  ["Form check beats the earlier squat result", "> 53 %", "56 % lab, 0.73 gym squats", "Reached"],
  ["Live pipeline: station, Kafka, Spark, watch", "working end to end", "75 ms, 137 tests", "Reached"],
  ["Stop rule catches real fatigue", "fatigued yes, fresh no", "4/5 fatigued, 0/8 fresh", "Reached"],
  ["RQ3 · personal baseline beats general", "higher AUC", "0.894 vs 0.840 (4 people)", "Trend only"],
  ["RQ4 · Model 1 on our phone", "≥ 0.80 acc., ≥ 0.65 F1", "0.70 acc., 0.50 F1", "Not reached"],
  ["Learned fatigue model beats the rule", "better than rule", "NO-GO on MM-Fit", "Not reached"],
  ["RQ2 · heart rate improves fatigue detection", "better than movement", "no data (HR missing when fatigued)", "Open"],
  ["Own sessions over several weeks", "3–6 weeks to failure", "22 sets, 1 day (injury)", "Not reached"],
], [3300, 2000, 2700, 1400]);
P("Five goals were reached, one shows a positive trend, and four were not reached. For each of the four we know the reason, and in three cases the reason is the data, not the method: there is no public dataset with video, heart rate and real fatigue together, and the recordings that would have provided it were stopped by the injury.");

// ------------------------------------------------------------------ 10 conclusion
H1("10. Conclusion and future work");
P("We built a complete system that goes from a phone camera and a watch to a coaching decision in about 75 ms, with three models trained by us and a Big Data layer that keeps the history of every rep. On public data, recognition and rep counting reach the targets on people the models never saw. Form checking works above chance on new people and in a gym setting. For fatigue, our honest conclusion is that the public data could not answer the question, and that a simple velocity-loss rule compared with the person's own baseline works on the only labelled fatigue data we could find.");
P("If we had to summarise what we learned as data scientists, it would be three things. First, **check what the data contains before modelling it**: we spent weeks on fatigue models for sets without fatigue. Second, **write the evaluation protocol before looking at the results**, and include simple baselines and controls; they are the ones that revealed our leakage. Third, **a negative result reported clearly is worth more than a positive one that does not survive a fair comparison**.");
P("The next steps follow directly from the open goals:");
B("**Record to-failure sessions** once Iheb has recovered: sets with varied effort (RPE ≤ 7 and ≥ 9) on at least three days. The protocol, the station and the quality check are ready. This would answer RQ2 and RQ3 on our own data.");
B("**Adapt Model 1 to the phone** by fine-tuning on our labelled sets, with leave-one-person-out evaluation.");
B("**Better form labels** from Fitness-AQA (real gym lifts, seven error types) and the QEVD coaching videos, both available for research on request.");
B("**Calibrate Model 2 per person**, comparing each set with the person's usual score after a few sets.");

// ------------------------------------------------------------------ refs
H1("References");
const refs = [
  "Strömbäck, D., Huang, S., Radu, V. (2020). MM-Fit: Multimodal deep learning for automatic exercise logging across sensing devices. *Proc. ACM IMWUT*, 4(4).",
  "Zhao, Z., Kiciroglu, S., Vinzant, H., Cheng, Y., Katircioglu, I., Salzmann, M., Fua, P. (2022). 3D pose based feedback for physical exercises. *ACCV 2022* (EC3D dataset).",
  "Elshafei, M., Shihab, E. (2021). Towards detecting biceps muscle fatigue in gym activity using wearables. *Sensors*, 21(3). Data: Zenodo record 3698242.",
  "Sánchez-Medina, L., González-Badillo, J. J. (2011). Velocity loss as an indicator of neuromuscular fatigue during resistance training. *Medicine & Science in Sports & Exercise*, 43(9).",
  "Bazarevsky, V., Grishchenko, I., Raveendran, K., Zhu, T., Zhang, F., Grundmann, M. (2020). BlazePose: On-device real-time body pose tracking. *CVPR Workshops*.",
  "Yan, S., Xiong, Y., Lin, D. (2018). Spatial temporal graph convolutional networks for skeleton-based action recognition. *AAAI*.",
  "Vaswani, A. et al. (2017). Attention is all you need. *NeurIPS*.",
  "Hu, H., Dong, S., Zhao, Y., Lian, D., Li, Z., Gao, S. (2022). TransRAC: Encoding multi-scale temporal correlation with transformers for repetitive action counting. *CVPR* (RepCount-A dataset).",
  "Zaharia, M. et al. (2016). Apache Spark: A unified engine for big data processing. *Communications of the ACM*, 59(11).",
  "Kreps, J., Narkhede, N., Rao, J. (2011). Kafka: A distributed messaging system for log processing. *NetDB Workshop*.",
];
refs.forEach((r, i) => children.push(new Paragraph({ children: [new TextRun({ text: `[${i + 1}] ` }), ...runs(r)], spacing: { after: 100 }, indent: { left: 440, hanging: 440 } })));

// ------------------------------------------------------------------ document
const heading = (size, before, after) => ({ run: { font: FONT, size, bold: true, color: INK }, paragraph: { spacing: { before, after }, keepNext: true } });
const doc = new Document({
  creator: "Yassine Nemri, Iheb Lamouchi",
  title: "AI Workout Coach · Final project report",
  styles: {
    default: { document: { run: { font: FONT, size: 22, color: INK } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true, ...heading(32, 360, 160), paragraph: { spacing: { before: 360, after: 160 }, keepNext: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true, ...heading(26, 240, 100), paragraph: { spacing: { before: 240, after: 100 }, keepNext: true, outlineLevel: 1 } },
      { id: "Heading3", name: "Heading 3", basedOn: "Normal", next: "Normal", quickFormat: true, ...heading(23, 180, 80), paragraph: { spacing: { before: 180, after: 80 }, keepNext: true, outlineLevel: 2 } },
    ],
  },
  numbering: { config: [
    { reference: "bul", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 560, hanging: 280 } } } }] },
    { reference: "num", levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 560, hanging: 320 } } } }] },
  ] },
  sections: [{
    properties: { page: { size: { width: 11906, height: 16838 }, margin: { top: 1418, bottom: 1418, left: 1418, right: 1418 } }, titlePage: true },
    footers: {
      default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ children: [PageNumber.CURRENT], size: 18, color: "666666" })] })] }),
      first: new Footer({ children: [] }),
    },
    children,
  }],
});
Packer.toBuffer(doc).then((b) => { fs.mkdirSync(path.dirname(OUT), { recursive: true }); fs.writeFileSync(OUT, b); console.log("wrote", OUT); });
