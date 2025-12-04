#!/usr/bin/env python3
"""
Real-time Training Monitor for Whisper Vietnamese ASR
Monitors training progress and provides live insights during training.
"""

import time
import sys
import json
import re
from pathlib import Path
from datetime import datetime, timedelta
from typing import Dict, List, Optional
from dataclasses import dataclass
import argparse

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

@dataclass
class LiveMetrics:
    """Real-time training metrics"""
    current_step: int = 0
    current_epoch: float = 0.0
    train_loss: Optional[float] = None
    eval_loss: Optional[float] = None
    learning_rate: Optional[float] = None
    wer: Optional[float] = None
    speed: Optional[float] = None
    eta: Optional[str] = None
    last_update: Optional[datetime] = None

class TrainingMonitor:
    """Real-time training progress monitor"""
    
    def __init__(self, log_file: str = "outputs/logs/training.log", 
                 update_interval: int = 5):
        self.log_file = Path(log_file)
        self.update_interval = update_interval
        self.metrics = LiveMetrics()
        self.start_time = None
        self.last_position = 0
        
        # Patterns for extracting metrics from logs
        self.patterns = {
            'step': r'step=(\d+)',
            'epoch': r'epoch=([\d.]+)',
            'train_loss': r'train_loss=([\d.]+)',
            'eval_loss': r'eval_loss=([\d.]+)',
            'learning_rate': r'learning_rate=([\de\-\+.]+)',
            'wer': r'eval_wer=([\d.]+)',
            'speed': r'(\d+\.?\d*)\s*it/s',
            'eta': r'(\d{2}:\d{2}:<\d{2})',
        }
    
    def monitor_training(self, duration_minutes: Optional[int] = None):
        """Monitor training progress in real-time"""
        self.start_time = datetime.now()
        end_time = self.start_time + timedelta(minutes=duration_minutes) if duration_minutes else None
        
        print("🚀 Whisper Vietnamese Training Monitor")
        print("=" * 50)
        print(f"📁 Monitoring: {self.log_file}")
        print(f"🔄 Update interval: {self.update_interval}s")
        if duration_minutes:
            print(f"⏱️  Duration: {duration_minutes} minutes")
        print("Press Ctrl+C to stop monitoring\n")
        
        try:
            while True:
                if end_time and datetime.now() > end_time:
                    print("⏰ Monitoring duration completed")
                    break
                    
                self._update_metrics()
                self._display_status()
                time.sleep(self.update_interval)
                
        except KeyboardInterrupt:
            print("\n⏹️  Monitoring stopped by user")
        except Exception as e:
            print(f"\n❌ Monitor error: {e}")
    
    def _update_metrics(self):
        """Update metrics from log file"""
        if not self.log_file.exists():
            return
            
        try:
            with open(self.log_file, 'r', encoding='utf-8') as f:
                f.seek(self.last_position)
                new_lines = f.readlines()
                self.last_position = f.tell()
                
            for line in new_lines:
                self._parse_line(line.strip())
                
        except Exception as e:
            print(f"Warning: Failed to read log file: {e}")
    
    def _parse_line(self, line: str):
        """Parse a single log line for metrics"""
        # Skip non-relevant lines
        if not any(keyword in line.lower() for keyword in 
                  ['step', 'epoch', 'loss', 'learning_rate', 'wer', 'it/s']):
            return
            
        # Extract metrics using regex patterns
        for metric, pattern in self.patterns.items():
            match = re.search(pattern, line)
            if match:
                try:
                    value = match.group(1)
                    if metric in ['step']:
                        setattr(self.metrics, metric, int(value))
                    elif metric in ['epoch', 'train_loss', 'eval_loss', 'learning_rate', 'wer', 'speed']:
                        setattr(self.metrics, metric, float(value))
                    elif metric == 'eta':
                        setattr(self.metrics, metric, value)
                    
                    self.metrics.last_update = datetime.now()
                except (ValueError, AttributeError):
                    continue
    
    def _display_status(self):
        """Display current training status"""
        # Clear screen (works on most terminals)
        print("\033[2J\033[H", end="")
        
        print("🚀 Whisper Vietnamese Training Monitor")
        print("=" * 50)
        
        # Training progress
        current_time = datetime.now()
        elapsed = current_time - self.start_time if self.start_time else timedelta(0)
        
        print(f"⏱️  Elapsed Time: {str(elapsed).split('.')[0]}")
        print(f"🔄 Last Update: {self.metrics.last_update.strftime('%H:%M:%S') if self.metrics.last_update else 'N/A'}")
        print()
        
        # Training metrics
        print("📊 Current Metrics:")
        print(f"  • Step: {self.metrics.current_step:,}")
        print(f"  • Epoch: {self.metrics.current_epoch:.3f}")
        
        if self.metrics.train_loss is not None:
            print(f"  • Train Loss: {self.metrics.train_loss:.6f}")
        if self.metrics.eval_loss is not None:
            print(f"  • Eval Loss: {self.metrics.eval_loss:.6f}")
        if self.metrics.wer is not None:
            print(f"  • WER: {self.metrics.wer:.3f}")
        if self.metrics.learning_rate is not None:
            print(f"  • Learning Rate: {self.metrics.learning_rate:.2e}")
        if self.metrics.speed is not None:
            print(f"  • Speed: {self.metrics.speed:.2f} it/s")
        if self.metrics.eta:
            print(f"  • ETA: {self.metrics.eta}")
        print()
        
        # Status indicators
        if self.metrics.last_update:
            time_since_update = (current_time - self.metrics.last_update).total_seconds()
            if time_since_update < 60:
                status = "🟢 Active"
            elif time_since_update < 300:
                status = "🟡 Slow"
            else:
                status = "🔴 Stalled"
        else:
            status = "⚪ Waiting for data"
            
        print(f"🔍 Status: {status}")
        
        # Performance insights
        insights = self._generate_insights()
        if insights:
            print("\n💡 Insights:")
            for insight in insights:
                print(f"  • {insight}")
        
        print(f"\n🔄 Next update in {self.update_interval}s...")
    
    def _generate_insights(self) -> List[str]:
        """Generate real-time training insights"""
        insights = []
        
        # Loss progression
        if self.metrics.train_loss is not None and self.metrics.eval_loss is not None:
            if self.metrics.eval_loss > self.metrics.train_loss * 1.5:
                insights.append("Potential overfitting detected (eval_loss >> train_loss)")
            elif self.metrics.train_loss > 2.0:
                insights.append("High training loss - model may need more training")
        
        # Learning rate
        if self.metrics.learning_rate is not None:
            if self.metrics.learning_rate < 1e-6:
                insights.append("Very low learning rate - training may be slow")
            elif self.metrics.learning_rate > 1e-3:
                insights.append("High learning rate - watch for instability")
        
        # WER performance
        if self.metrics.wer is not None:
            if self.metrics.wer < 0.1:
                insights.append("Excellent WER performance (< 10%)")
            elif self.metrics.wer > 0.5:
                insights.append("High WER - model needs more training")
        
        # Speed analysis
        if self.metrics.speed is not None:
            if self.metrics.speed < 0.1:
                insights.append("Very slow training speed - check GPU utilization")
            elif self.metrics.speed > 2.0:
                insights.append("Good training speed")
        
        return insights

    def check_training_health(self) -> Dict:
        """Check overall training health"""
        health = {
            'status': 'unknown',
            'issues': [],
            'recommendations': []
        }
        
        if not self.log_file.exists():
            health['status'] = 'no_log'
            health['issues'].append('Training log file not found')
            return health
        
        # Check recent activity
        log_stat = self.log_file.stat()
        last_modified = datetime.fromtimestamp(log_stat.st_mtime)
        time_since_update = (datetime.now() - last_modified).total_seconds()
        
        if time_since_update > 600:  # 10 minutes
            health['status'] = 'stalled'
            health['issues'].append('No recent log updates (> 10 minutes)')
            health['recommendations'].append('Check if training process is still running')
        elif time_since_update > 120:  # 2 minutes
            health['status'] = 'slow'
            health['issues'].append('Slow log updates (> 2 minutes)')
        else:
            health['status'] = 'active'
        
        # Check for errors in recent logs
        try:
            with open(self.log_file, 'r', encoding='utf-8') as f:
                lines = f.readlines()[-100:]  # Check last 100 lines
                
            error_count = sum(1 for line in lines if 'ERROR' in line)
            if error_count > 0:
                health['issues'].append(f'Recent errors detected: {error_count}')
                health['recommendations'].append('Check error messages in log file')
        except:
            pass
        
        return health


def main():
    parser = argparse.ArgumentParser(description="Monitor Whisper Vietnamese training")
    parser.add_argument("--log-file", default="outputs/logs/training.log",
                       help="Training log file to monitor")
    parser.add_argument("--interval", type=int, default=5,
                       help="Update interval in seconds")
    parser.add_argument("--duration", type=int,
                       help="Monitor duration in minutes")
    parser.add_argument("--health-check", action="store_true",
                       help="Perform health check and exit")
    
    args = parser.parse_args()
    
    monitor = TrainingMonitor(args.log_file, args.interval)
    
    if args.health_check:
        health = monitor.check_training_health()
        print(f"Training Status: {health['status'].upper()}")
        
        if health['issues']:
            print("\n⚠️  Issues Found:")
            for issue in health['issues']:
                print(f"  • {issue}")
        
        if health['recommendations']:
            print("\n💡 Recommendations:")
            for rec in health['recommendations']:
                print(f"  • {rec}")
        
        return 0 if health['status'] == 'active' else 1
    
    monitor.monitor_training(args.duration)
    return 0


if __name__ == "__main__":
    sys.exit(main())