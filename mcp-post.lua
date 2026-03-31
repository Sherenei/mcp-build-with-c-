-- 请求计数器，用于生成不同的id
counter = 0

-- 初始化函数（每个线程执行一次）
function setup(thread)
   thread:set("id", counter)
   counter = counter + 1
end

-- 每个请求前执行
function init(args)
   -- 从参数获取session_id
   session_id = args[1] or "default-session-id"
   
   -- 生成唯一的请求ID
   request_id = "req-" .. os.time() .. "-" .. math.random(1000, 9999)
   
   -- 构造请求体
   wrk.body = string.format([[
{
    "jsonrpc": "2.0",
    "method": "tools/call",
    "params": {
        "name": "add",
        "arguments": {
            "a": %d,
            "b": %d
        }
    },
    "id": "%s"
}
]], math.random(1, 100), math.random(1, 100), request_id)
   
   -- 设置请求头
   wrk.headers["Content-Type"] = "application/json"
   wrk.headers["Content-Length"] = tostring(#wrk.body)
end

-- 请求延迟函数（可选）
function delay()
   -- 可以添加随机延迟模拟真实场景
   -- return math.random(10, 50) / 1000 -- 10-50ms延迟
   return 0  -- 无延迟，极限压测
end

-- 响应处理（可选，用于验证）
function response(status, headers, body)
   if status ~= 200 then
      print("Error: " .. status)
      print(body)
   end
   
   -- 可以在这里解析响应，验证结果
   -- 但会降低压测性能，建议只在调试时使用
end