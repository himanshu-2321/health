(function (global) {
  "use strict";

  const GUIDE_DATA = {
    dehydration: {
      title: "Dehydration",
      badge: "Fluid & Thermal Balance",
      color: "#0B6E99",
      whatIsIt:
        "Dehydration happens when your body loses more water and electrolytes than you take in. Lower blood plasma volume forces your heart to beat faster at rest to keep blood pressure steady.",
      watchSigns: [
        "Resting heart rate rises 6–15 bpm above your normal baseline without exercise",
        "Lower heart rate variability (HRV) paired with warm ambient temperature (>30°C)",
        "Low fluid intake (<1,000 ml) or 5+ hours without water",
        "Fatigue, dry mouth, dark urine, or mild dizziness on standing"
      ],
      precautions: [
        "Drink steady small amounts of water throughout the day rather than waiting until thirsty",
        "Add electrolytes or a pinch of salt and lemon during hot weather or sweating",
        "Take shaded or cooled breaks when ambient temperature exceeds 30°C",
        "Heart Failure note: If your doctor set a daily fluid limit, follow your prescribed limit instead of drinking extra water"
      ],
      seekCare: [
        "Confusion, fainting, inability to keep fluids down, or no urination for 8+ hours",
        "Rapid pulse (>120 bpm at rest) with fever or chest discomfort"
      ]
    },
    pots: {
      title: "POTS",
      badge: "Orthostatic Heart Rate Spike",
      color: "#7C3AED",
      whatIsIt:
        "Postural Orthostatic Tachycardia Syndrome (POTS) is an autonomic circulation condition where blood pools in the lower body upon standing, causing a sustained heart rate jump of 30+ bpm (40+ bpm in ages 12–19) within 10 minutes of standing without a major drop in blood pressure.",
      watchSigns: [
        "Heart rate jumps +30 bpm or more when moving from lying/sitting to quiet standing",
        "Standing spike happens during low motion (walking/exercise MET is low)",
        "Lightheadedness, palpitations, brain fog, or shakiness while upright",
        "Symptoms improve quickly when sitting or lying back down"
      ],
      precautions: [
        "Stand up slowly in stages (lie → sit for 30 seconds → stand)",
        "Stay hydrated and discuss physician-guided electrolyte or compression stocking strategies",
        "Avoid prolonged motionless standing in warm rooms or hot showers",
        "Perform gentle recumbent exercise (rowing, recumbent cycling, swimming) if cleared by a clinician"
      ],
      seekCare: [
        "Repeated episodes across multiple days with near-fainting or fainting",
        "Request a formal clinical Active Stand Test or Tilt-Table Test; rule out anemia, thyroid issues, or medication effects"
      ]
    },
    heart_failure: {
      title: "Heart Failure Deterioration",
      badge: "Multi-Day Fluid & Workload Trend",
      color: "#B91C1C",
      whatIsIt:
        "Heart failure means the heart muscle cannot pump blood efficiently enough to meet daily demands. Before acute hospitalization, fluid buildup and stress hormone activation typically cause subtle multi-day changes in resting pulse, sleep breathing, and walking tolerance.",
      watchSigns: [
        "Gradual resting heart rate drift (+8 to +15 bpm above your personal baseline over 3–7 days)",
        "Sharp drop in daily walking steps (>40–60% below your normal daily average)",
        "Waking up breathless at night (orthopnea / PND) or needing extra pillows to sleep",
        "Sudden weight gain from fluid retention, ankle/leg swelling, or unusual exhaustion"
      ],
      precautions: [
        "Track daily morning weight, resting pulse, and step count at the same time each day",
        "Take prescribed heart medications consistently; never stop or adjust doses on your own",
        "Limit excess dietary sodium and strictly follow any doctor-prescribed daily fluid limit",
        "Watch multi-day trends rather than reacting to a single workout or noisy watch reading"
      ],
      seekCare: [
        "Call your cardiologist promptly if resting HR drifts up for 2+ days alongside falling steps or night breathlessness",
        "Seek emergency care immediately for severe shortness of breath at rest, chest pain, blue lips, or fainting"
      ]
    }
  };

  global.HealthGuideData = GUIDE_DATA;
})(typeof window !== "undefined" ? window : globalThis);
