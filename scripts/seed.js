const database = db.getSiblingDB("project_db");

const predictions = [
  {
    _id: "mock-001",
    label: "happy",
    confidence: 0.94,
    face_count: 1,
    captured_at: new Date("2026-12-02T14:00:00Z"),
    source: "mock",
    status: "recognized",
    model: "mock",
    detector: "mock"
  },
  {
    _id: "mock-002",
    label: "neutral",
    confidence: 0.88,
    face_count: 1,
    captured_at: new Date("2026-12-02T14:01:00Z"),
    source: "mock",
    status: "recognized",
    model: "mock",
    detector: "mock"
  }
];

const rounds = [
  {
    _id: "mock-round-001",
    target: "happy",
    detected: "happy",
    success: true,
    played_at: new Date("2026-12-02T14:00:00Z"),
    source: "mock"
  },
  {
    _id: "mock-round-002",
    target: "surprise",
    detected: "neutral",
    success: false,
    played_at: new Date("2026-12-02T14:01:00Z"),
    source: "mock"
  }
];

predictions.forEach((record) => {
  database.predictions.replaceOne(
    { _id: record._id },
    record,
    { upsert: true }
  );
});

rounds.forEach((record) => {
  database.game_rounds.replaceOne(
    { _id: record._id },
    record,
    { upsert: true }
  );
});

print("Mock predictions:");
printjson(database.predictions.find({ source: "mock" }).toArray());

print("Mock rounds:");
printjson(database.game_rounds.find({ source: "mock" }).toArray());
