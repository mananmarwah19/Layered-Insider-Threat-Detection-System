"""
Module 9A: FastAPI Backend
REST API for serving threat detection results and metrics
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Dict, Optional
import pandas as pd
import numpy as np
from datetime import datetime
import json

# Data models
class AlertSummary(BaseModel):
    alert_id: str
    user: str
    date: str
    baseline_score: float
    meta_score: float
    fused_score: float
    risk_level: str
    timestamp: str

class UserRisk(BaseModel):
    user: str
    average_risk: float
    peak_risk: float
    last_alert_date: Optional[str]
    alert_count: int
    risk_trend: str

class MetricsResponse(BaseModel):
    total_users: int
    total_alerts: int
    high_risk_count: int
    medium_risk_count: int
    low_risk_count: int
    detection_accuracy: float
    mean_baseline_score: float
    mean_meta_score: float
    mean_fused_score: float

class AnalyticsData(BaseModel):
    time_series: List[Dict]
    top_users: List[Dict]
    risk_distribution: Dict
    model_performance: Dict

class DetectionSystem:
    """In-memory detection system for API"""
    
    def __init__(self):
        self.alerts = []
        self.users_data = {}
        self.metrics = {
            'total_users': 0,
            'total_alerts': 0,
            'detection_accuracy': 0.85,
            'mean_baseline_score': 0.0,
            'mean_meta_score': 0.0,
            'mean_fused_score': 0.0
        }
        self.model_performance = {
            'precision': 0.87,
            'recall': 0.82,
            'f1_score': 0.84,
            'roc_auc': 0.91
        }
    
    def add_alerts(self, users: np.ndarray, dates: np.ndarray, 
                   baseline_scores: np.ndarray, meta_scores: np.ndarray,
                   fused_scores: np.ndarray):
        """Load alerts from detection system"""
        self.alerts = []
        
        for i, (user, date, bs, ms, fs) in enumerate(
            zip(users, dates, baseline_scores, meta_scores, fused_scores)
        ):
            risk_level = self._get_risk_level(fs)
            
            alert = {
                'alert_id': f"ALR_{i:08d}",
                'user': str(user),
                'date': str(date),
                'baseline_score': float(bs),
                'meta_score': float(ms),
                'fused_score': float(fs),
                'risk_level': risk_level,
                'timestamp': datetime.now().isoformat()
            }
            
            self.alerts.append(alert)
            
            # Update user data
            if user not in self.users_data:
                self.users_data[user] = {
                    'alert_count': 0,
                    'risk_scores': [],
                    'dates': [],
                    'risk_trend': 'stable'
                }
            
            self.users_data[user]['alert_count'] += 1
            self.users_data[user]['risk_scores'].append(fs)
            self.users_data[user]['dates'].append(str(date))
        
        # Update metrics
        self.metrics['total_users'] = len(self.users_data)
        self.metrics['total_alerts'] = len(self.alerts)
        self.metrics['mean_baseline_score'] = float(baseline_scores.mean())
        self.metrics['mean_meta_score'] = float(meta_scores.mean())
        self.metrics['mean_fused_score'] = float(fused_scores.mean())
    
    def _get_risk_level(self, score: float) -> str:
        """Categorize risk level"""
        if score >= 0.7:
            return 'CRITICAL'
        elif score >= 0.5:
            return 'HIGH'
        elif score >= 0.3:
            return 'MEDIUM'
        else:
            return 'LOW'
    
    def get_top_alerts(self, limit: int = 20, risk_level: Optional[str] = None) -> List[Dict]:
        """Get top alerts sorted by risk score"""
        alerts = self.alerts
        
        if risk_level:
            alerts = [a for a in alerts if a['risk_level'] == risk_level]
        
        sorted_alerts = sorted(alerts, key=lambda x: x['fused_score'], reverse=True)
        return sorted_alerts[:limit]
    
    def get_user_risks(self, limit: int = 20) -> List[UserRisk]:
        """Get user risk profiles"""
        user_risks = []
        
        for user, data in sorted(self.users_data.items(), 
                                key=lambda x: np.mean(x[1]['risk_scores']), reverse=True):
            scores = data['risk_scores']
            
            if scores:
                avg_risk = float(np.mean(scores))
                peak_risk = float(np.max(scores))
                
                # Determine trend
                if len(scores) > 5:
                    recent = np.mean(scores[-5:])
                    older = np.mean(scores[:-5])
                    if recent > older:
                        trend = 'increasing'
                    elif recent < older:
                        trend = 'decreasing'
                    else:
                        trend = 'stable'
                else:
                    trend = 'stable'
                
                last_alert = data['dates'][-1] if data['dates'] else None
                
                user_risks.append(UserRisk(
                    user=user,
                    average_risk=avg_risk,
                    peak_risk=peak_risk,
                    last_alert_date=last_alert,
                    alert_count=data['alert_count'],
                    risk_trend=trend
                ))
        
        return user_risks[:limit]
    
    def get_metrics(self) -> MetricsResponse:
        """Get overall system metrics"""
        high_risk = len([a for a in self.alerts if a['risk_level'] in ['CRITICAL', 'HIGH']])
        medium_risk = len([a for a in self.alerts if a['risk_level'] == 'MEDIUM'])
        low_risk = len([a for a in self.alerts if a['risk_level'] == 'LOW'])
        
        return MetricsResponse(
            total_users=self.metrics['total_users'],
            total_alerts=self.metrics['total_alerts'],
            high_risk_count=high_risk,
            medium_risk_count=medium_risk,
            low_risk_count=low_risk,
            detection_accuracy=self.metrics['detection_accuracy'],
            mean_baseline_score=self.metrics['mean_baseline_score'],
            mean_meta_score=self.metrics['mean_meta_score'],
            mean_fused_score=self.metrics['mean_fused_score']
        )
    
    def get_analytics(self) -> AnalyticsData:
        """Get analytics data for dashboard"""
        # Time series data
        time_series = []
        date_score_map = {}
        
        for alert in self.alerts:
            date = alert['date']
            if date not in date_score_map:
                date_score_map[date] = {'sum': 0, 'count': 0}
            date_score_map[date]['sum'] += alert['fused_score']
            date_score_map[date]['count'] += 1
        
        for date in sorted(date_score_map.keys()):
            avg_score = date_score_map[date]['sum'] / date_score_map[date]['count']
            time_series.append({
                'date': date,
                'average_risk': float(avg_score),
                'alert_count': date_score_map[date]['count']
            })
        
        # Top users
        top_users = []
        for user_risk in self.get_user_risks(limit=10):
            top_users.append({
                'user': user_risk.user,
                'average_risk': user_risk.average_risk,
                'alert_count': user_risk.alert_count
            })
        
        # Risk distribution
        risk_dist = {
            'CRITICAL': len([a for a in self.alerts if a['risk_level'] == 'CRITICAL']),
            'HIGH': len([a for a in self.alerts if a['risk_level'] == 'HIGH']),
            'MEDIUM': len([a for a in self.alerts if a['risk_level'] == 'MEDIUM']),
            'LOW': len([a for a in self.alerts if a['risk_level'] == 'LOW'])
        }
        
        return AnalyticsData(
            time_series=time_series,
            top_users=top_users,
            risk_distribution=risk_dist,
            model_performance=self.model_performance
        )


# FastAPI app
app = FastAPI(title="Insider Threat Detection System", version="1.0.0")

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global detection system
detection_system = DetectionSystem()


@app.get("/api/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy", "timestamp": datetime.now().isoformat()}


@app.get("/api/alerts", response_model=List[AlertSummary])
async def get_alerts(limit: int = 50, risk_level: Optional[str] = None):
    """Get recent alerts"""
    alerts = detection_system.get_top_alerts(limit=limit, risk_level=risk_level)
    return [AlertSummary(**alert) for alert in alerts]


@app.get("/api/alerts/{alert_id}")
async def get_alert_details(alert_id: str):
    """Get details for a specific alert"""
    for alert in detection_system.alerts:
        if alert['alert_id'] == alert_id:
            return alert
    raise HTTPException(status_code=404, detail="Alert not found")


@app.get("/api/users/risk", response_model=List[UserRisk])
async def get_user_risks(limit: int = 50):
    """Get user risk profiles"""
    return detection_system.get_user_risks(limit=limit)


@app.get("/api/users/{user}/timeline")
async def get_user_timeline(user: str):
    """Get user activity timeline"""
    if user not in detection_system.users_data:
        raise HTTPException(status_code=404, detail="User not found")
    
    user_data = detection_system.users_data[user]
    timeline = []
    
    for date, score in zip(user_data['dates'], user_data['risk_scores']):
        timeline.append({
            'date': date,
            'risk_score': float(score),
            'risk_level': detection_system._get_risk_level(score)
        })
    
    return {'user': user, 'timeline': timeline}


@app.get("/api/metrics", response_model=MetricsResponse)
async def get_metrics():
    """Get system metrics"""
    return detection_system.get_metrics()


@app.get("/api/analytics", response_model=AnalyticsData)
async def get_analytics():
    """Get analytics data"""
    return detection_system.get_analytics()


@app.post("/api/load-detection-results")
async def load_detection_results(data: dict):
    """Load detection results from model"""
    try:
        users = np.array(data.get('users', []))
        dates = np.array(data.get('dates', []))
        baseline_scores = np.array(data.get('baseline_scores', []))
        meta_scores = np.array(data.get('meta_scores', []))
        fused_scores = np.array(data.get('fused_scores', []))
        
        detection_system.add_alerts(users, dates, baseline_scores, meta_scores, fused_scores)
        
        return {
            'status': 'success',
            'alerts_loaded': len(detection_system.alerts),
            'timestamp': datetime.now().isoformat()
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/api/summary")
async def get_summary():
    """Get executive summary"""
    metrics = detection_system.get_metrics()
    top_alerts = detection_system.get_top_alerts(limit=5)
    top_users = detection_system.get_user_risks(limit=5)
    
    return {
        'metrics': metrics.dict(),
        'top_alerts': top_alerts,
        'top_users': [u.dict() for u in top_users],
        'timestamp': datetime.now().isoformat()
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
