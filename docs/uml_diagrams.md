# UML & System Diagrams

All diagrams use Mermaid syntax and render directly in GitHub, VS Code Markdown Preview, and Antigravity.

## 1. Use Case Diagram (Flowchart View)

```mermaid
flowchart LR
    Driver((Driver))
    Admin((Administrator))
    Contact((Emergency Contact))

    subgraph DMS["Driver Monitoring System"]
        UC1["Register / Login"]
        UC2["Manage Vehicle & Emergency Profile"]
        UC3["Start / Stop Live Camera Monitoring"]
        UC4["Receive Real-Time Audio & Visual Alerts"]
        UC5["View / Acknowledge Incident History"]
        UC6["Export Incident CSV Reports"]
        UC7["Manage Driver Accounts"]
        UC8["Inspect AI Engine Readiness & Thresholds"]
        UC9["Receive Critical Alert Notification"]
    end

    Driver --> UC1
    Driver --> UC2
    Driver --> UC3
    Driver --> UC4
    Driver --> UC5
    Driver --> UC6

    Admin --> UC1
    Admin --> UC5
    Admin --> UC6
    Admin --> UC7
    Admin --> UC8

    UC4 -.-> UC9
    UC9 --> Contact
```

## 2. Class Diagram (Backend Core)

```mermaid
classDiagram
    class MonitoringPipeline {
        +DrowsinessDetector drowsiness
        +AlcoholRiskDetector alcohol
        +CardiacDistressDetector distress
        +RiskEngine risk_engine
        +int frames_processed
        +float peak_risk_score
        +float avg_fps
        +process_frame(frame_bgr, timestamp)
        +engines_info()
        +reset()
    }

    class DrowsinessDetector {
        +str engine_name
        +analyze(frame_bgr, timestamp) DrowsinessResult
        +reset()
        +close()
    }

    class AlcoholRiskDetector {
        +str engine_name
        +str yolo_status
        +analyze(frame_bgr, timestamp, drowsiness) AlcoholResult
        +reset()
    }

    class CardiacDistressDetector {
        +str engine_name
        +analyze(frame_bgr, timestamp, drowsiness) DistressResult
        +reset()
        +close()
    }

    class RiskEngine {
        +float _ema_score
        +evaluate(timestamp, drowsy, alcohol, distress) RiskAssessment
        +reset()
    }

    MonitoringPipeline *-- DrowsinessDetector
    MonitoringPipeline *-- AlcoholRiskDetector
    MonitoringPipeline *-- CardiacDistressDetector
    MonitoringPipeline *-- RiskEngine
```

## 3. Sequence Diagram (Real-Time Alert Flow)

```mermaid
sequenceDiagram
    actor D as Driver
    participant UI as React Monitor Page
    participant WS as FastAPI WebSocket
    participant P as MonitoringPipeline
    participant RE as RiskEngine
    participant AL as Alert Dispatcher
    participant DB as Database

    D->>UI: Click "Start Monitoring"
    UI->>DB: POST /api/sessions/start (via REST)
    UI->>WS: Connect /api/monitor/ws/monitor?token=...&session_id=...
    WS-->>UI: {"type": "ready", "engines": ...}

    loop Every ~220ms
        UI->>WS: {"type": "frame", "image": "data:image/jpeg;base64,..."}
        WS->>P: process_frame(frame_bgr)
        P->>RE: evaluate(drowsy, alcohol, distress)
        RE-->>P: RiskAssessment + triggers[]
        alt Trigger fired & outside cooldown
            WS->>AL: dispatch_triggers(db, user, session_id, triggers)
            AL->>DB: INSERT incidents & alert_logs
            AL-->>WS: saved_incidents[]
        end
        WS-->>UI: {"type": "telemetry", "risk": ..., "boxes": ..., "saved_incidents": ...}
        UI-->>D: Update canvas overlay, charts & audio alarm
    end
```

## 4. Entity-Relationship (ER) Diagram

```mermaid
erDiagram
    USERS ||--o| DRIVER_PROFILES : "has"
    USERS ||--o{ MONITORING_SESSIONS : "starts"
    USERS ||--o{ INCIDENTS : "triggers"
    MONITORING_SESSIONS ||--o{ INCIDENTS : "records"
    INCIDENTS ||--o{ ALERT_LOGS : "dispatches"

    USERS {
        int id PK
        string email UK
        string full_name
        string password_hash
        string role
        bool is_active
        datetime created_at
    }
    DRIVER_PROFILES {
        int id PK
        int user_id FK
        string vehicle_plate
        string emergency_contact_name
        string emergency_contact_email
        string emergency_contact_phone
    }
    MONITORING_SESSIONS {
        int id PK
        int user_id FK
        datetime started_at
        datetime ended_at
        int frames_processed
        float peak_risk_score
        float avg_fps
        string status
    }
    INCIDENTS {
        int id PK
        int session_id FK
        int user_id FK
        string category
        string severity
        float risk_score
        float confidence
        string summary
        bool acknowledged
        datetime detected_at
    }
    ALERT_LOGS {
        int id PK
        int incident_id FK
        string channel
        string recipient
        string delivery_status
        string detail
    }
```

## 5. Risk Engine State Diagram

```mermaid
stateDiagram-v2
    [*] --> Normal
    Normal --> Warning : EMA score >= 40
    Warning --> High : EMA score >= 65
    High --> Critical : EMA score >= 82 or Distress Emergency
    Warning --> Normal : EMA score < 40
    High --> Warning : EMA score < 65
    Critical --> High : EMA score < 82
```
