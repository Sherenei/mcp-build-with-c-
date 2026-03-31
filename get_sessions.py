#!/usr/bin/env python3
import requests
import time
import sys
import re

def get_session_id_simple(server_url, timeout=5):
    """不使用 sseclient，直接解析 SSE 流"""
    try:
        # 建立 SSE 连接
        response = requests.get(
            f"{server_url}/sse", 
            stream=True, 
            timeout=timeout,
            headers={'Accept': 'text/event-stream'}
        )
        
        # 读取第一行数据
        for line in response.iter_lines():
            if line:
                line = line.decode('utf-8')
                if line.startswith('event: endpoint'):
                    # 读取下一行 data
                    data_line = next(response.iter_lines()).decode('utf-8')
                    if data_line.startswith('data:'):
                        # 提取 session_id
                        match = re.search(r'session_id=([^"]+)', data_line)
                        if match:
                            return match.group(1)
            break  # 只读第一组事件
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
    return None

def verify_session(server_url, session_id):
    """验证session是否可用"""
    try:
        ping_data = {
            "jsonrpc": "2.0",
            "method": "ping",
            "id": "test"
        }
        
        response = requests.post(
            f"{server_url}/messages?session_id={session_id}",
            json=ping_data,
            timeout=3
        )
        
        if response.status_code == 200:
            result = response.json()
            return 'result' in result
    except:
        pass
    return False

if __name__ == "__main__":
    server_url = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8080"
    count = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    
    print(f"Getting {count} sessions from {server_url}...")
    
    sessions = []
    for i in range(count):
        print(f"  Getting session {i+1}...", end='', flush=True)
        sid = get_session_id_simple(server_url)
        if sid:
            if verify_session(server_url, sid):
                sessions.append(sid)
                print(f" ✓ {sid[:8]}...")
            else:
                print(" ✗ (验证失败)")
        else:
            print(" ✗")
        time.sleep(0.2)
    
    # 保存到文件
    with open("sessions.txt", "w") as f:
        for sid in sessions:
            f.write(sid + "\n")
    
    print(f"\n✅ 成功获取 {len(sessions)} 个有效session，已保存到 sessions.txt")